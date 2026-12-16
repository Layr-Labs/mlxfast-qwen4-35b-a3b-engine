// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Hyper-connection mixer for decode and short MTP verify windows in two
// launches (three with DARKBLOOM_QWEN4_HC_TWO_LAUNCH=0) instead of the
// compiled trace's ~10 graph nodes. Decode is bound
// by host graph construction, so the node count is the cost.
//
// 1. `qwen4_hc_norm`: the pending injection keep(hyper + branch ⊗ inject)
//    and the grouped RMS norm. The sum of squares repeats MLX's
//    `row_reduce_looped` order: H/4 threads read 4 values each, then
//    simd_sum, threadgroup memory, simd_sum. MLX takes that kernel while
//    the reduction has fewer than 32 rows, so this path serves T ≤ 7.
// 2. `Qwen4ExpHCHybrid`: the low-rank down rows and the inject rows.
// 3. `qwen4_hc_upmix`: the up projection with the canonical per-row QMV
//    arithmetic (`Qwen4ExpAffineQMV`). Each simdgroup computes rows c, c+H,
//    c+2H and c+3H on x = silu(mix / hc) built in bfloat16, then
//    sigmoid × streams and MLX's `col_reduce_small` bfloat16 sum order
//    × 1/hc. One more threadgroup writes the injection 2·σ(raw / hc).
//
// Every rounding step and order is the compiled trace's, so the outputs
// are bit-identical to it (`Qwen4ExpHCFusedTests`).
// Kill: DARKBLOOM_QWEN4_HC_FUSED=0.
//
// `qwen4_moe` calls of two or more token rows (verify windows, folded
// multirow rows) compute the up-mix input silu(mix / hc) once per value in
// launch A instead of in every up-mix SIMD group (`actOnce`, the same bits).
// Kill: DARKBLOOM_QWEN4_HC_ACT_ONCE=0.
//
// Prefill chunks (T > 16) run `qwen4_hc_norm` and `qwen4_hc_tail` around
// the canonical projections (see `prefillPlan`). Kill:
// DARKBLOOM_QWEN4_HC_PREFILL=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum Qwen4ExpHCFusedInvocation: Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var calls = 0

    nonisolated(unsafe) private static var prefillCalls = 0

    static func record() { lock.withLock { calls += 1 } }
    public static func snapshot() -> Int { lock.withLock { calls } }
    static func recordPrefill() { lock.withLock { prefillCalls += 1 } }
    nonisolated(unsafe) private static var actCalls = 0
    static func recordAct() { lock.withLock { actCalls += 1 } }
    /// Mixers whose up-mix read launch A's activations (`actOnce`).
    public static func actSnapshot() -> Int { lock.withLock { actCalls } }
    /// Prefill mixers that took the norm and tail kernels.
    public static func prefillSnapshot() -> Int { lock.withLock { prefillCalls } }
}

enum Qwen4ExpHCFused {
    static let envFlag = "DARKBLOOM_QWEN4_HC_FUSED"
    /// MLX reduces the norm with `row_reduce_looped` below 32 rows (T·hc).
    static let maxTokens = 7

    static func isEnabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        guard let raw = environment[envFlag]?.trimmingCharacters(in: .whitespaces).lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    /// The banks and shapes these kernels reproduce exactly; nil otherwise.
    /// `foldedRows`: the window holds independent decode rows (exact
    /// multirow), not one request's verify columns. Every kernel here is per
    /// token, so each row equals its own T = 1 launch at any window up to the
    /// hybrid projection's limit; `maxTokens` only bounds where a verify
    /// window still equals the compiled trace.
    static func plan(
        hyper: MLXArray, norm: Qwen4ExpRMSNorm, down: Linear, injection: Linear?, up: Linear,
        hcCount: Int, hiddenSize: Int, foldedRows: Bool = false, wideSplit: Int = 16,
        actOnce: Bool = false, fold: Bool = false, foldRPT8: Bool = false
    ) -> Plan? {
        let widest = foldedRows ? Qwen4ExpHCHybrid.maxFoldedTokens : maxTokens
        guard isEnabled(), hcCount == 4, let injection,
            hyper.ndim == 3, hyper.dim(0) == 1, (1 ... widest).contains(hyper.dim(1)),
            hyper.dtype == .bfloat16, hyper.dim(2) == hcCount * hiddenSize,
            hiddenSize > 1024, hiddenSize <= 4096, hiddenSize.isMultiple(of: 128),
            norm.groupSize == hiddenSize, norm.dimensions == hcCount * hiddenSize,
            norm.weight.dtype == .bfloat16 || norm.weight.dtype == .float32,
            let bank = Qwen4ExpHCHybrid.compatible(down: down, injection: injection),
            bank.width == hcCount * hiddenSize,
            let upBank = up as? QuantizedLinear,
            ObjectIdentifier(type(of: upBank)) == ObjectIdentifier(QuantizedLinear.self),
            upBank.bias == nil, upBank.mode == .affine, let upBiases = upBank.biases,
            upBank.scales.dtype == .bfloat16, upBiases.dtype == .bfloat16,
            upBank.weight.dtype == .uint32
        else { return nil }
        let rows = bank.rows
        let outputs = hcCount * hiddenSize
        let upWeightCols = rows * upBank.bits / 32
        let upScaleCols = rows / upBank.groupSize
        guard
            Qwen4ExpAffineQMV.matchesDecodeGeometry(
                tokens: 1, inputDim: rows, outputDim: outputs, bits: upBank.bits,
                groupSize: upBank.groupSize),
            upBank.weight.ndim == 2, upBank.weight.shape2 == (outputs, upWeightCols),
            upBank.scales.ndim == 2, upBank.scales.shape2 == (outputs, upScaleCols),
            upBiases.ndim == 2, upBiases.shape2 == (outputs, upScaleCols)
        else { return nil }
        return Plan(
            rows: rows, hidden: hiddenSize, hcCount: hcCount, up: upBank,
            packsPerThread: Qwen4ExpAffineQMV.packsPerThread(
                inputDim: rows, outputDim: outputs, bits: upBank.bits),
            windowLimit: widest, wideSplit: wideSplit, actOnce: actOnce, fold: fold,
            foldRPT8: foldRPT8, validatedBank: bank)
    }

    struct Plan {
        let rows: Int
        let hidden: Int
        let hcCount: Int
        let up: QuantizedLinear
        let packsPerThread: Int
        /// Widest window this plan launches (folded rows go past `maxTokens`).
        var windowLimit: Int = Qwen4ExpHCFused.maxTokens
        /// The model's default wide-launch split (32 for `qwen4_moe`, 16
        /// otherwise); `hcSplit(for:)` applies the overrides.
        var wideSplit: Int = 16
        /// `qwen4_moe` (`actOnceApplies`): calls of two or more token rows may
        /// take launch A's activations (`actOnce`).
        var actOnce: Bool = false
        /// `Qwen4ExpHCFold`: the wide launch folds the norm into its qdot pass
        /// where `Qwen4ExpHCFold.covers` the bank.
        var fold: Bool = false
        /// `Qwen4ExpHCFoldRPT8` (opt-in): folded windows of `minTokens` or
        /// more tokens take 8 down rows a threadgroup where self-checked.
        var foldRPT8: Bool = false
        /// Already-validated down/injection bank from `plan(...)` so `normHybrid`
        /// does not re-validate the same modules within one HC invocation.
        var validatedBank:
            (down: QuantizedLinear, injection: QuantizedLinear, rows: Int, width: Int)? = nil
    }

    private static let launchCacheLimit = 256
    private static let launchCacheLock = NSLock()

    private struct UpmixLaunchKey: Hashable {
        let kernel: ObjectIdentifier
        let tokens: Int
        let hidden: Int
        let hcCount: Int
        let rows: Int
        let dtype: DType
        let bits: Int
        let groupSize: Int
        let packsPerThread: Int
        let grouped: Bool
    }

    nonisolated(unsafe) private static var upmixLaunchCache:
        [UpmixLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedUpmixLaunch(
        for key: UpmixLaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = upmixLaunchCache[key] { return cached }
            let launch = build()
            if upmixLaunchCache.count < launchCacheLimit {
                upmixLaunchCache[key] = launch
            }
            return launch
        }
    }

    private struct NormHybridWideLaunchKey: Hashable {
        let kernel: ObjectIdentifier
        let tokens: Int
        let hidden: Int
        let hcCount: Int
        let bankRows: Int
        let dtype: DType
        let weightDType: DType
        let residual: Bool
        let downBits: Int
        let injectBits: Int
        let staged: Int
        let warm: Bool
        let split: Int
        let irpt: Int
        let minor: Bool
        let hasFold: Bool
        let foldRows: Int
        let pfw: Bool
        let writesAct: Bool
    }

    nonisolated(unsafe) private static var normHybridWideLaunchCache:
        [NormHybridWideLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedNormHybridWideLaunch(
        for key: NormHybridWideLaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = normHybridWideLaunchCache[key] { return cached }
            let launch = build()
            if normHybridWideLaunchCache.count < launchCacheLimit {
                normHybridWideLaunchCache[key] = launch
            }
            return launch
        }
    }

    private struct NormHybridSplitLaunchKey: Hashable {
        let kernel: ObjectIdentifier
        let tokens: Int
        let hidden: Int
        let hcCount: Int
        let bankRows: Int
        let dtype: DType
        let weightDType: DType
        let residual: Bool
        let downBits: Int
        let injectBits: Int
        let staged: Int
    }

    nonisolated(unsafe) private static var normHybridSplitLaunchCache:
        [NormHybridSplitLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedNormHybridSplitLaunch(
        for key: NormHybridSplitLaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = normHybridSplitLaunchCache[key] { return cached }
            let launch = build()
            if normHybridSplitLaunchCache.count < launchCacheLimit {
                normHybridSplitLaunchCache[key] = launch
            }
            return launch
        }
    }

    /// Single-precision normalizer as MLX's `NumberOfElements` computes it.
    private static let scalarLock = NSLock()
    nonisolated(unsafe) private static var scalars: [String: MLXArray] = [:]

    private static func scalar(_ value: Float, key: String) -> MLXArray {
        scalarLock.withLock {
            if let cached = scalars[key] { return cached }
            let array = MLXArray([value])
            eval(array)
            scalars[key] = array
            return array
        }
    }

    /// `(hidden, mixed, injection)`. `pending` is the previous branch's
    /// injection; without it `hyper` is the stream itself.
    static func apply(
        _ plan: Plan, hyper: MLXArray, pending: (branch: MLXArray, injection: MLXArray)?,
        norm: Qwen4ExpRMSNorm, down: Linear, injection: Linear, tokenGrouped: Bool? = nil
    ) -> (MLXArray, MLXArray, MLXArray)? {
        if tokenGrouped == nil, Qwen4ExpStageRepeat.spec == nil,
            let fast = applyFast(
                plan, hyper: hyper, pending: pending, norm: norm, down: down,
                injection: injection, needInjection: true)
        {
            return fast
        }
        let tokens = hyper.dim(1)
        let width = plan.hcCount * plan.hidden
        let inverse = scalar(Float(1.0 / Double(plan.hidden)), key: "inv\(plan.hidden)")
        let eps = scalar(norm.eps, key: "eps\(norm.eps.bitPattern)")
        let residual = pending != nil
        let act = actOnceWanted(
            plan, tokens: tokens, tokenGrouped: tokenGrouped, down: down, injection: injection)
        // Norm + down/inject: one launch (`normHybrid`) or two.
        func stageA(_ hyper: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray?)? {
            let branch = pending?.branch ?? hyper
            let inject = pending?.injection ?? hyper
            if let folded = normHybrid(
                plan, hyper: hyper, branch: branch, inject: inject, residual: residual,
                norm: norm, eps: eps, inverse: inverse, down: down, injection: injection,
                tokenGrouped: tokenGrouped, act: act)
            {
                return folded
            }
            let normOutputs = normKernel(
                [hyper, branch, inject, norm.weight, eps, inverse],
                template: [
                    ("T", hyper.dtype), ("WT", norm.weight.dtype), ("H", plan.hidden),
                    ("RESIDUAL", residual),
                ],
                grid: (plan.hidden / 4, plan.hcCount, tokens),
                threadGroup: (plan.hidden / 4, 1, 1),
                outputShapes: [[1, tokens, width], [1, tokens, width]],
                outputDTypes: [hyper.dtype, hyper.dtype])
            guard
                let projected = Qwen4ExpHCHybrid.apply(
                    normOutputs[1], down: down, injection: injection,
                    maxTokens: max(plan.windowLimit, Qwen4ExpHCHybrid.maxTokens),
                    tokenGrouped: tokenGrouped)
            else { return nil }
            return (residual ? normOutputs[0] : hyper, normOutputs[1], projected, nil)
        }
        let hyperInput = Qwen4ExpStageRepeat.chained("hc.a", hyper) { stageA($0)?.2 ?? $0 }
        guard let stagedA = stageA(hyperInput) else { return nil }
        let (hidden, normed, combinedOut, activated) = stagedA
        guard let upBiases = plan.up.biases else { return nil }
        // `Qwen4ExpHCHybrid.tokenGrouped`: one threadgroup per column tile
        // holds every token's two simdgroups.
        let grouped = Qwen4ExpHCHybrid.groups(tokens: tokens, override: tokenGrouped)
        // `actOnce`: the up-mix reads launch A's activations.
        let actKernel = activated == nil ? nil : (grouped ? groupedUpmixActKernel : upmixActKernel)
        let selectedUpmixKernel = actKernel ?? (grouped ? groupedUpmixKernel : upmixKernel)
        let upmixLaunch = cachedUpmixLaunch(
            for: UpmixLaunchKey(
                kernel: ObjectIdentifier(selectedUpmixKernel),
                tokens: tokens,
                hidden: plan.hidden,
                hcCount: plan.hcCount,
                rows: plan.rows,
                dtype: hyper.dtype,
                bits: plan.up.bits,
                groupSize: plan.up.groupSize,
                packsPerThread: plan.packsPerThread,
                grouped: grouped)
        ) {
            selectedUpmixKernel.prepare(
                template: [
                    ("T", hyper.dtype), ("BITS", plan.up.bits), ("GS", plan.up.groupSize),
                    ("K_SIZE", plan.rows), ("H", plan.hidden),
                    ("PACKS_PER_THREAD", plan.packsPerThread),
                ],
                grid: grouped
                    ? (32, 2 * tokens * (plan.hidden / 2 + 1), 1)
                    : (32, 2 * (plan.hidden / 2 + 1), tokens),
                threadGroup: grouped ? (32, 2 * tokens, 1) : (32, 2, 1),
                outputShapes: [[1, tokens, plan.hidden], [1, tokens, plan.hcCount]],
                outputDTypes: [hyper.dtype, hyper.dtype])
        }
        func upmix(_ combined: MLXArray) -> [MLXArray] {
            if actKernel != nil, let activated {
                return upmixLaunch([
                    combined, plan.up.weight, plan.up.scales, upBiases, normed, activated,
                ])
            }
            return upmixLaunch([combined, plan.up.weight, plan.up.scales, upBiases, normed])
        }
        let combined = Qwen4ExpStageRepeat.chained("hc.b", combinedOut) { upmix($0)[0] }
        let mixed = upmix(combined)
        Qwen4ExpHCFusedInvocation.record()
        if actKernel != nil { Qwen4ExpHCFusedInvocation.recordAct() }
        return (hidden, mixed[0], mixed[1])
    }

    // MARK: Prefill

    /// Prefill chunks wider than the compiled mixer (T > 16): the norm and
    /// the stream mix run as one kernel each around the canonical
    /// projections, so the f32 norm temporaries and the [T, hc·H] gate and
    /// product never reach memory. MLX reduces the norm with
    /// `row_reduce_simple` from 32 rows on, which has `row_reduce_looped`'s
    /// per-row order (ceil(H/4) threads rounded to 32 for H > 1024, four
    /// reads each, simd_sum, threadgroup memory, simd_sum), and the stream
    /// mean with `col_reduce_small` at every T, so `qwen4_hc_norm` and
    /// `qwen4_hc_tail` keep the canonical bits. Kill:
    /// DARKBLOOM_QWEN4_HC_PREFILL=0.
    static let prefillEnvFlag = "DARKBLOOM_QWEN4_HC_PREFILL"
    static func isPrefillEnabled(
        environment: [String: String] = Qwen4ExpEnvironment.snapshot
    ) -> Bool {
        guard
            let raw = environment[prefillEnvFlag]?.trimmingCharacters(in: .whitespaces)
                .lowercased()
        else { return true }
        return !["0", "false", "off", "no"].contains(raw)
    }

    struct PrefillPlan {
        let hidden: Int
        let hcCount: Int
    }

    static func prefillPlan(
        hyper: MLXArray, norm: Qwen4ExpRMSNorm, hcCount: Int, hiddenSize: Int
    ) -> PrefillPlan? {
        guard isPrefillEnabled(), hcCount == 4,
            hyper.ndim == 3, hyper.dim(0) == 1,
            hyper.dim(1) > Qwen4ExpHyperConnectionCompile.maxCompiledWidth,
            hyper.dtype == .bfloat16, hyper.dim(2) == hcCount * hiddenSize,
            hiddenSize > 1024, hiddenSize <= 4096, hiddenSize.isMultiple(of: 128),
            norm.groupSize == hiddenSize, norm.dimensions == hcCount * hiddenSize,
            norm.weight.dtype == .bfloat16 || norm.weight.dtype == .float32
        else { return nil }
        return PrefillPlan(hidden: hiddenSize, hcCount: hcCount)
    }

    /// `(hidden, normed)`: the pending injection (if any) and the grouped
    /// RMS norm of every token. `hidden` is `hyper` without a pending
    /// injection.
    static func normalize(
        _ plan: PrefillPlan, hyper: MLXArray,
        pending: (branch: MLXArray, injection: MLXArray)?, norm: Qwen4ExpRMSNorm
    ) -> (MLXArray, MLXArray) {
        let tokens = hyper.dim(1)
        let width = plan.hcCount * plan.hidden
        let inverse = scalar(Float(1.0 / Double(plan.hidden)), key: "inv\(plan.hidden)")
        let eps = scalar(norm.eps, key: "eps\(norm.eps.bitPattern)")
        let residual = pending != nil
        let outputs = normKernel(
            [
                hyper, pending?.branch ?? hyper, pending?.injection ?? hyper, norm.weight, eps,
                inverse,
            ],
            template: [
                ("T", hyper.dtype), ("WT", norm.weight.dtype), ("H", plan.hidden),
                ("RESIDUAL", residual),
            ],
            grid: (plan.hidden / 4, plan.hcCount, tokens),
            threadGroup: (plan.hidden / 4, 1, 1),
            outputShapes: [[1, tokens, residual ? width : 1], [1, tokens, width]],
            outputDTypes: [hyper.dtype, hyper.dtype])
        return (residual ? outputs[0] : hyper, outputs[1])
    }

    /// `(mixed, injection)` from the up projection's raw rows: σ(up) times
    /// the normed streams, averaged over the streams, and 2·σ(raw / hc) of
    /// the inject rows (`injectRaw` nil: ones, the final mixer's).
    static func tail(
        _ plan: PrefillPlan, up: MLXArray, normed: MLXArray, injectRaw: MLXArray?
    ) -> (MLXArray, MLXArray) {
        let tokens = normed.dim(1)
        let outputs = tailKernel(
            [up, normed, injectRaw ?? normed],
            template: [("T", normed.dtype), ("H", plan.hidden), ("INJECT", injectRaw != nil)],
            grid: (plan.hidden, tokens, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[1, tokens, plan.hidden], [1, tokens, plan.hcCount]],
            outputDTypes: [normed.dtype, normed.dtype])
        Qwen4ExpHCFusedInvocation.recordPrefill()
        let injection =
            injectRaw == nil
            ? MLXArray.ones([1, tokens, plan.hcCount], dtype: normed.dtype) : outputs[1]
        return (outputs[0], injection)
    }

    private static let tailKernel = MLXFast.metalKernel(
        name: "qwen4_hc_tail",
        inputNames: ["up", "normed", "raw"],
        outputNames: ["mixed", "injection"],
        source: tailSource,
        header: tailHeader,
        ensureRowContiguous: true)

    static let normKernel = MLXFast.metalKernel(
        name: "qwen4_hc_norm",
        inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv"],
        outputNames: ["hidden", "normed"],
        source: normSource,
        header: "",
        ensureRowContiguous: true)

    private static let upmixKernel = MLXFast.metalKernel(
        name: "qwen4_hc_upmix",
        inputNames: ["combined", "w", "scales", "biases", "normed"],
        outputNames: ["mixed", "injection"],
        source: upmixSource,
        header: upmixHeader,
        ensureRowContiguous: true)

    private static let groupedUpmixKernel = MLXFast.metalKernel(
        name: "qwen4_hc_upmix_tg",
        inputNames: ["combined", "w", "scales", "biases", "normed"],
        outputNames: ["mixed", "injection"],
        source: Qwen4ExpHCHybrid.groupedSource(
            upmixSource,
            token: "const uint tok = threadgroup_position_in_grid.z;",
            simdgroup: "const uint sg = simdgroup_index_in_threadgroup;"),
        header: upmixHeader,
        ensureRowContiguous: true)

    /// `upmixKernel` reading the up-mix input from `act` (launch A's
    /// activations, `actOnce`); nil when its source could not be derived.
    private static let upmixActKernel: MLXFast.MLXFastKernel? = qwen4HCUpmixActSource.map {
        MLXFast.metalKernel(
            name: "qwen4_hc_upmix_act",
            inputNames: ["combined", "w", "scales", "biases", "normed", "act"],
            outputNames: ["mixed", "injection"],
            source: $0,
            header: upmixHeader,
            ensureRowContiguous: true)
    }

    private static let groupedUpmixActKernel: MLXFast.MLXFastKernel? =
        qwen4HCUpmixActSource.flatMap { source -> MLXFast.MLXFastKernel? in
            let token = "const uint tok = threadgroup_position_in_grid.z;"
            let simdgroup = "const uint sg = simdgroup_index_in_threadgroup;"
            guard source.components(separatedBy: token).count == 2,
                source.components(separatedBy: simdgroup).count == 2
            else { return nil }
            return MLXFast.metalKernel(
                name: "qwen4_hc_upmix_act_tg",
                inputNames: ["combined", "w", "scales", "biases", "normed", "act"],
                outputNames: ["mixed", "injection"],
                source: Qwen4ExpHCHybrid.groupedSource(source, token: token, simdgroup: simdgroup),
                header: upmixHeader,
                ensureRowContiguous: true)
        }

    /// Tests only: whether both act-once up-mix kernels exist.
    static var actKernelsAvailable: Bool {
        upmixActKernel != nil && groupedUpmixActKernel != nil
            && qwen4HCNormHybridWideActSource(rows: 256, tokenMinor: false) != nil
    }
}

/// `upmixSource` reading x from `act` (launch A wrote silu(mix / hc) once per
/// value with `hcu_input`'s ops) instead of recomputing it; nil unless both of
/// the source's input reads occur exactly once.
let qwen4HCUpmixActSource: String? = qwen4HCUpmixActDerived(upmixSource)

func qwen4HCUpmixActDerived(_ source: String) -> String? {
    let main = "xb[i] = hcu_input(mix, col + i);"
    let tail = "xb[i] = (col + i < K_SIZE) ? hcu_input(mix, col + i) : T(0);"
    guard source.components(separatedBy: main).count == 2,
        source.components(separatedBy: tail).count == 2
    else { return nil }
    return
        source
        .replacingOccurrences(of: main, with: "xb[i] = act[size_t(tok) * K_SIZE + col + i];")
        .replacingOccurrences(
            of: tail,
            with: "xb[i] = (col + i < K_SIZE) ? act[size_t(tok) * K_SIZE + col + i] : T(0);")
}

// One threadgroup per (token, stream); thread t owns values [4t, 4t + 4).
private let normSource = """
    const uint lid = thread_position_in_threadgroup.x;
    const uint nthreads = threads_per_threadgroup.x;
    const uint stream = threadgroup_position_in_grid.y;
    const uint tok = threadgroup_position_in_grid.z;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint nsimd = nthreads / 32;
    const size_t base = (size_t(tok) * 4 + stream) * H + lid * 4;
    const size_t branch_base = size_t(tok) * H + lid * 4;
    float xs[4];
    float total = 0.0f;
    for (int i = 0; i < 4; ++i) {
        T h;
        if (RESIDUAL) {
            T b = branch[branch_base + i];
            T g = inject[tok * 4 + stream];
            T weighted = b * g;
            h = hyper[base + i] + weighted;
            hidden[base + i] = h;
        } else {
            h = hyper[base + i];
        }
        float y = static_cast<float>(h);
        xs[i] = y;
        float sq = y * y;
        total = sq + total;
    }
    threadgroup float shared[32];
    threadgroup float row_sum[1];
    float partial = simd_sum(total);
    if (lane == 0) {
        shared[simd_gid] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float value = (lid < nsimd) ? shared[lid] : 0.0f;
    float sum = simd_sum(value);
    if (lid == 0) {
        row_sum[0] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = row_sum[0] * inv[0];
    float shifted = mean + eps[0];
    float r = metal::precise::rsqrt(shifted);
    for (int i = 0; i < 4; ++i) {
        float scaled = xs[i] * r;
        float factor = 1.0f + static_cast<float>(weight[stream * H + lid * 4 + i]);
        float out = scaled * factor;
        normed[base + i] = static_cast<T>(out);
    }
    """

// MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.
// The QMV helpers are `Qwen4ExpAffineQMV`'s, reading x from registers.
private let upmixHeader = """
    using namespace metal;

    template <int bits>
    inline constexpr short hcu_pack_factor() {
        return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
    }

    template <int bits>
    inline constexpr short hcu_bytes_per_pack() {
        constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
        return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
    }

    template <typename T>
    inline T hcu_sigmoid(T x) {
        auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        return (x < 0) ? y : 1 - y;
    }

    template <typename T, int N, int bits>
    inline float hcu_load_vector(const thread T* x, thread float* xt) {
        float sum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 16.0f;
                xt[i + 2] = x[i + 2] / 256.0f;
                xt[i + 3] = x[i + 3] / 4096.0f;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3]
                    + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 32.0f;
                xt[i + 2] = x[i + 2] / 4.0f;
                xt[i + 3] = x[i + 3] / 128.0f;
                xt[i + 4] = x[i + 4] / 16.0f;
                xt[i + 5] = x[i + 5] / 2.0f;
                xt[i + 6] = x[i + 6] / 64.0f;
                xt[i + 7] = x[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) {
                sum += x[i];
                xt[i] = x[i];
            }
        }
        return sum;
    }

    template <int N, int bits>
    inline float hcu_qdot(
        const device uint8_t* w,
        const thread float* xt,
        float scale,
        float bias,
        float sum) {
        float accum = 0.0f;
        if (bits == 4) {
            const device uint16_t* ws = (const device uint16_t*)w;
            for (int i = 0; i < N / 4; ++i) {
                accum +=
                    (xt[4 * i] * (ws[i] & 0x000f)
                     + xt[4 * i + 1] * (ws[i] & 0x00f0)
                     + xt[4 * i + 2] * (ws[i] & 0x0f00)
                     + xt[4 * i + 3] * (ws[i] & 0xf000));
            }
        } else if (bits == 5) {
            for (int i = 0; i < N / 8; ++i) {
                const thread float* x8 = xt + 8 * i;
                const device uint8_t* wb = w + 5 * i;
                accum += (wb[0] & 0x1f) * x8[0];
                accum += (wb[0] & 0xe0) * x8[1];
                accum += (wb[1] & 0x3) * (x8[1] * 256.0f);
                accum += (wb[1] & 0x7c) * x8[2];
                accum += (wb[1] & 0x80) * x8[3];
                accum += (wb[2] & 0xf) * (x8[3] * 256.0f);
                accum += (wb[2] & 0xf0) * x8[4];
                accum += (wb[3] & 0x1) * (x8[4] * 256.0f);
                accum += (wb[3] & 0x3e) * x8[5];
                accum += (wb[3] & 0xc0) * x8[6];
                accum += (wb[4] & 0x7) * (x8[6] * 256.0f);
                accum += (wb[4] & 0xf8) * x8[7];
            }
        } else if (bits == 6) {
            for (int i = 0; i < N / 4; ++i) {
                const thread float* x4 = xt + 4 * i;
                const device uint8_t* wb = w + 3 * i;
                accum += (wb[0] & 0x3f) * x4[0];
                accum += (wb[0] & 0xc0) * x4[1];
                accum += (wb[1] & 0x0f) * (x4[1] * 256.0f);
                accum += (wb[1] & 0xf0) * x4[2];
                accum += (wb[2] & 0x03) * (x4[2] * 256.0f);
                accum += (wb[2] & 0xfc) * x4[3];
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
        }
        return scale * accum + sum * bias;
    }

    /// x = silu(mix / hc) in T, exactly as the trace's elementwise ops.
    template <typename T>
    inline T hcu_input(const device T* mix, int index) {
        T scaled = mix[index] / T(4.0f);
        T gate = hcu_sigmoid(scaled);
        T activated = scaled * gate;
        return activated;
    }
    """

// Simdgroup (tg, sg) owns column c = 2·tg + sg: up rows c + s·H, s < 4.
// Threadgroup H/2 writes the injection tail.
private let upmixSource = """
    constexpr int PF = hcu_pack_factor<BITS>();
    constexpr int BP = hcu_bytes_per_pack<BITS>();
    constexpr int PPT = PACKS_PER_THREAD;
    constexpr int VPT = PF * PPT;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = GS / VPT;
    constexpr int ROWS_OUT = 4 * H;
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tok = threadgroup_position_in_grid.z;
    const device T* mix = combined + size_t(tok) * (K_SIZE + 4);

    if (tg == uint(H / 2)) {
        if (sg == 0 && lane < 4) {
            T raw = mix[K_SIZE + lane];
            T scaled = raw / T(4.0f);
            T gate = hcu_sigmoid(scaled);
            T doubled = T(2.0f) * gate;
            injection[tok * 4 + lane] = doubled;
        }
        return;
    }

    const int column = int(tg) * 2 + int(sg);
    // The stream values the mix reads at the end, loaded before the
    // projection so their latency overlaps it.
    T stream_pre[4];
    for (int s = 0; s < 4; ++s) {
        stream_pre[s] = normed[size_t(tok) * ROWS_OUT + column + s * H];
    }
    const int in_vec_size_w = K_SIZE * BP / PF;
    const int in_vec_size_g = K_SIZE / GS;
    const device uint8_t* ws[4];
    const device T* sc[4];
    const device T* bs[4];
    for (int s = 0; s < 4; ++s) {
        const int n = column + s * H;
        ws[s] = (const device uint8_t*)w + n * in_vec_size_w + int(lane) * PPT * BP;
        sc[s] = scales + n * in_vec_size_g + int(lane) / SCALE_STEP;
        bs[s] = biases + n * in_vec_size_g + int(lane) / SCALE_STEP;
    }
    float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float xv[VPT];
    T xb[VPT];
    int k = 0;
    for (; k + BLOCK <= K_SIZE; k += BLOCK) {
        const int col = k + int(lane) * VPT;
        for (int i = 0; i < VPT; ++i) {
            xb[i] = hcu_input(mix, col + i);
        }
        float sum = hcu_load_vector<T, VPT, BITS>(xb, xv);
        for (int s = 0; s < 4; ++s) {
            result[s] += hcu_qdot<VPT, BITS>(
                ws[s], xv, float(sc[s][0]), float(bs[s][0]), sum);
            ws[s] += BLOCK * BP / PF;
            sc[s] += BLOCK / GS;
            bs[s] += BLOCK / GS;
        }
    }
    if (k < K_SIZE) {
        const int col = k + int(lane) * VPT;
        if (col < K_SIZE) {
            for (int i = 0; i < VPT; ++i) {
                xb[i] = (col + i < K_SIZE) ? hcu_input(mix, col + i) : T(0);
            }
            float sum = hcu_load_vector<T, VPT, BITS>(xb, xv);
            for (int s = 0; s < 4; ++s) {
                result[s] += hcu_qdot<VPT, BITS>(
                    ws[s], xv, float(sc[s][0]), float(bs[s][0]), sum);
            }
        }
    }
    T up[4];
    for (int s = 0; s < 4; ++s) {
        up[s] = T(simd_sum(result[s]));
    }
    if (lane == 0) {
        T zero = T(0);
        T total = zero;
        for (int s = 0; s < 4; ++s) {
            T gate = hcu_sigmoid(up[s]);
            T product = gate * stream_pre[s];
            T lifted = product + zero;
            total = s == 0 ? lifted : lifted + total;
        }
        T mean = total * T(0.25f);
        mixed[size_t(tok) * H + column] = mean;
    }
    """

// MARK: - Two launches: the norm folded into the hybrid projection

/// `qwen4_hc_norm` and `Qwen4ExpHCHybrid` in ONE launch, with the hybrid's
/// long per-lane block chains split across SIMD groups. One 256-thread
/// threadgroup per (8 down rows, token), plus one for the 4 inject rows:
///   1. The four stream sums of squares in `qwen4_hc_norm`'s exact order:
///      thread t of a stream's H/4-thread row adds the squares of its values
///      [4t, 4t + 4) in order, each 32 threads `simd_sum`, then one
///      `simd_sum` of the H/128 partials (lanes past them add zero). SIMD
///      group j takes half of stream j / 2's virtual SIMD groups, its lanes
///      playing each one's 32 threads in turn, so every `simd_sum` sees the
///      norm launch's values in its lane order.
///   2. The down tiles write the pending injection (`hidden`) and the normed
///      streams, a strided share each.
///   3. The hybrid's down rows (`qmv_fast`: 4 rows a SIMD group, one block of
///      32 lanes x VPT values per step): every block's per-lane `hc_qdot` is
///      the same value wherever it is computed, so the four SIMD groups of a
///      row quad each compute a quarter of the blocks, the first one adding
///      its own in order and the others' from threadgroup memory after
///      them, the lane chain `((0 + q0) + q1) + ...` of the stock traversal.
///      Then `simd_sum`. The inject rows (standalone N = 4 `qmv`) split their
///      block chain over all eight SIMD groups the same way.
///   The normed inputs are rebuilt in registers with the norm launch's
///   arithmetic. The up-mix launch is unchanged, so every output keeps the
///   three-launch bits; a 34-step chain becomes a 9-step one.
/// Windows run one token per grid slice (the token-grouped layout is for
/// the three-launch path). `DARKBLOOM_QWEN4_HC_TWO_LAUNCH=0` keeps three
/// launches.
extension Qwen4ExpHCFused {
    static let twoLaunchEnabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_TWO_LAUNCH"]?
            .trimmingCharacters(in: .whitespaces).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var twoLaunchOverride: Bool?
    static var twoLaunch: Bool { twoLaunchOverride ?? twoLaunchEnabledByEnvironment }

    static func packFactor(_ bits: Int) -> Int { bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits) }

    /// Row-blocks of per-lane qdot values the split launch stages in
    /// threadgroup memory (the down traversal's chains in quarters, the
    /// inject traversal's in eighths), or nil where the blocks do not split
    /// evenly or would pass 28 KB.
    static func stagedBlocks(hidden: Int, width: Int, downBits: Int, injectBits: Int) -> Int? {
        let downBlock = packFactor(downBits) * 2 * 32
        let injectBlock = packFactor(injectBits) * 32
        guard width.isMultiple(of: downBlock * 4), width.isMultiple(of: injectBlock * 8),
            hidden.isMultiple(of: downBlock), hidden.isMultiple(of: injectBlock)
        else { return nil }
        let downBlocks = width / downBlock
        let injectBlocks = width / injectBlock
        let staged = max(
            2 * 4 * (downBlocks - downBlocks / 4), 4 * (injectBlocks - injectBlocks / 8))
        return staged * 32 * 4 <= 28 * 1024 ? staged : nil
    }

    /// `(hidden, normed, combined, act)` for the up-mix launch, or nil where
    /// the hybrid projection or this split does not apply. `act`: the wide
    /// launch also writes silu(combined / hc) of the down rows (`actOnce`);
    /// nil where it did not.
    static func normHybrid(
        _ plan: Plan, hyper: MLXArray, branch: MLXArray, inject: MLXArray, residual: Bool,
        norm: Qwen4ExpRMSNorm, eps: MLXArray, inverse: MLXArray, down: Linear,
        injection: Linear, tokenGrouped: Bool?, act: Bool = false
    ) -> (hidden: MLXArray, normed: MLXArray, combined: MLXArray, act: MLXArray?)? {
        let tokens = hyper.dim(1)
        let width = plan.hcCount * plan.hidden
        let validatedBank:
            (down: QuantizedLinear, injection: QuantizedLinear, rows: Int, width: Int)?
        if let cached = plan.validatedBank, cached.down === down, cached.injection === injection {
            validatedBank = cached
        } else {
            validatedBank = Qwen4ExpHCHybrid.compatible(down: down, injection: injection)
        }
        guard twoLaunch, Qwen4ExpHCHybrid.isEnabled(),
            let bank = validatedBank,
            bank.width == width,
            Qwen4ExpHCHybrid.eligible(
                hyper, width: width,
                maxTokens: max(plan.windowLimit, Qwen4ExpHCHybrid.maxTokens)),
            plan.hidden.isMultiple(of: 256), plan.hidden / 128 <= 32,
            let downBiases = bank.down.biases, let injectBiases = bank.injection.biases
        else { return nil }
        // Sixteen-way split (one 4-row quad a threadgroup) where it fits.
        let split = hcSplit(for: plan, tokens: tokens)
        let irpt = injectRowsPerGroup(split: split)
        if let staged = wideStagedBlocks(
            hidden: plan.hidden, width: width, downBits: bank.down.bits,
            injectBits: bank.injection.bits, split: split), bank.rows % 4 == 0
        {
            // Several tokens (exact multirow rows folded into one window, or a
            // verify window): token-minor dispatch order, every token's
            // threadgroup of one weight quad back to back, so the quad is read
            // once for all of them. Each threadgroup's arithmetic is unchanged.
            let minor = tokens > 1 && plan.windowLimit > maxTokens && tokenMinorEnabled
            // `plan.fold`: the norm folded into the qdot pass (`Qwen4ExpHCFold`,
            // the same bits) where it covers this bank and split.
            // `plan.foldRPT8` (`Qwen4ExpHCFoldRPT8`, opt-in): 8 rows a threadgroup
            // for windows of `minTokens` or more tokens where its self-check passed.
            let foldRows =
                Qwen4ExpHCFoldRPT8.wanted(
                    plan, tokens: tokens, width: width, bankRows: bank.rows,
                    downBits: bank.down.bits, injectBits: bank.injection.bits, split: split,
                    staged: staged, tokenMinor: minor, act: act, residual: residual)
                ? Qwen4ExpHCFoldRPT8.downRows : Qwen4ExpHCFold.foldRows(tokens: tokens)
            let foldKernel =
                plan.fold
                    && Qwen4ExpHCFold.covers(
                        hidden: plan.hidden, width: width, rows: bank.rows,
                        downBits: bank.down.bits, injectBits: bank.injection.bits, split: split,
                        groupRows: foldRows)
                ? normHybridFoldKernel(rows: bank.rows, tokenMinor: minor, act: act) : nil
            let groupRows = foldKernel != nil ? foldRows : 4
            let actKernel =
                act && foldKernel == nil
                ? normHybridWideActKernel(rows: bank.rows, tokenMinor: minor) : nil
            let writesAct = act && (foldKernel != nil || actKernel != nil)
            let selectedKernel =
                foldKernel ?? actKernel
                ?? normHybridWideKernel(rows: bank.rows, tokenMinor: minor)
            let hasFold = foldKernel != nil
            let pfw = hasFold ? Qwen4ExpHCFold.prefetch(tokens: tokens) : false
            let launch = cachedNormHybridWideLaunch(
                for: NormHybridWideLaunchKey(
                    kernel: ObjectIdentifier(selectedKernel),
                    tokens: tokens,
                    hidden: plan.hidden,
                    hcCount: plan.hcCount,
                    bankRows: bank.rows,
                    dtype: hyper.dtype,
                    weightDType: norm.weight.dtype,
                    residual: residual,
                    downBits: bank.down.bits,
                    injectBits: bank.injection.bits,
                    staged: staged,
                    warm: warmWeights,
                    split: split,
                    irpt: irpt,
                    minor: minor,
                    hasFold: hasFold,
                    foldRows: hasFold ? foldRows : 0,
                    pfw: pfw,
                    writesAct: writesAct)
            ) {
                let foldTemplate: [(String, any KernelTemplateArg)] =
                    hasFold ? [("RPT", foldRows), ("PFW", pfw)] : []
                return selectedKernel.prepare(
                    template: [
                        ("T", hyper.dtype), ("WT", norm.weight.dtype), ("H", plan.hidden),
                        ("RESIDUAL", residual), ("DOWN_BITS", bank.down.bits),
                        ("INJECT_BITS", bank.injection.bits), ("K", width), ("STAGED", staged),
                        ("WARM", warmWeights), ("SPLIT", split), ("IRPT", irpt),
                    ] + foldTemplate,
                    grid: minor
                        ? (32 * split, tokens, bank.rows / groupRows + 4 / irpt)
                        : (32 * split, bank.rows / groupRows + 4 / irpt, tokens),
                    threadGroup: (32 * split, 1, 1),
                    outputShapes: [
                        residual ? [1, tokens, width] : [1], [1, tokens, width],
                        [1, tokens, bank.rows + plan.hcCount],
                    ] + (writesAct ? [[1, tokens, bank.rows]] : []),
                    outputDTypes: [hyper.dtype, hyper.dtype, hyper.dtype]
                        + (writesAct ? [hyper.dtype] : []))
            }
            let outputs = launch([
                hyper, branch, inject, norm.weight, eps, inverse, bank.down.weight,
                bank.down.scales, downBiases, bank.injection.weight, bank.injection.scales,
                injectBiases,
            ])
            Qwen4ExpHCHybridInvocation.recordNative()
            if foldKernel != nil { Qwen4ExpHCFoldInvocation.record() }
            if foldKernel != nil, foldRows == Qwen4ExpHCFoldRPT8.downRows {
                Qwen4ExpHCFoldRPT8Invocation.record()
            }
            return (
                residual ? outputs[0] : hyper, outputs[1], outputs[2],
                writesAct ? outputs[3] : nil
            )
        }
        guard
            let staged = stagedBlocks(
                hidden: plan.hidden, width: width, downBits: bank.down.bits,
                injectBits: bank.injection.bits)
        else { return nil }
        let tiles = bank.rows / 8
        let splitKernel = normHybridKernel(rows: bank.rows)
        let splitLaunch = cachedNormHybridSplitLaunch(
            for: NormHybridSplitLaunchKey(
                kernel: ObjectIdentifier(splitKernel),
                tokens: tokens,
                hidden: plan.hidden,
                hcCount: plan.hcCount,
                bankRows: bank.rows,
                dtype: hyper.dtype,
                weightDType: norm.weight.dtype,
                residual: residual,
                downBits: bank.down.bits,
                injectBits: bank.injection.bits,
                staged: staged)
        ) {
            splitKernel.prepare(
                template: [
                    ("T", hyper.dtype), ("WT", norm.weight.dtype), ("H", plan.hidden),
                    ("RESIDUAL", residual), ("DOWN_BITS", bank.down.bits),
                    ("INJECT_BITS", bank.injection.bits), ("K", width), ("STAGED", staged),
                ],
                grid: (256, tiles + 1, tokens),
                threadGroup: (256, 1, 1),
                outputShapes: [
                    residual ? [1, tokens, width] : [1], [1, tokens, width],
                    [1, tokens, bank.rows + plan.hcCount],
                ],
                outputDTypes: [hyper.dtype, hyper.dtype, hyper.dtype])
        }
        let outputs = splitLaunch([
            hyper, branch, inject, norm.weight, eps, inverse, bank.down.weight,
            bank.down.scales, downBiases, bank.injection.weight, bank.injection.scales,
            injectBiases,
        ])
        Qwen4ExpHCHybridInvocation.recordNative()
        return (residual ? outputs[0] : hyper, outputs[1], outputs[2], nil)
    }

    /// `DARKBLOOM_QWEN4_HC_WARM=1` (tuning): the sixteen-way launch touches
    /// its weight lines before the norm. The same values either way.
    static let warmWeights =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_WARM"] == "1"

    /// `DARKBLOOM_QWEN4_HC_WIDE_SPLIT=0` keeps the four-way split (8 rows a
    /// threadgroup).
    static let wideSplitEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_WIDE_SPLIT"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var wideSplitOverride: Bool?

    /// SIMD groups that share a row-quad's K blocks in the wide launch: 16,
    /// or 32 (1024-thread threadgroups, the inject rows two to a threadgroup
    /// so their staged chains fit). Every row's per-block qdots and lane
    /// chain order are the same at either width. The plan's model default
    /// (32 for `qwen4_moe`, 16 for the other Qwen4 models) for one-token
    /// calls; folded multirow rows and verify windows (several tokens) keep
    /// 16 (on sd2 the 32-way launch was 1.4% slower at eight rows).
    /// `DARKBLOOM_QWEN4_HC_SPLIT=16|32` sets every call (`=16` is the kill
    /// switch).
    static let hcSplitByEnvironment: Int? = {
        switch Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_SPLIT"] {
        case "16": return 16
        case "32": return 32
        default: return nil
        }
    }()
    /// Tests only (nil: the environment's or the plan's choice).
    @TaskLocal static var hcSplitOverride: Int?
    static func hcSplit(for plan: Plan, tokens: Int = 1) -> Int {
        hcSplitOverride ?? hcSplitByEnvironment
            ?? defaultSplit(modelSplit: plan.wideSplit, tokens: tokens)
    }

    /// The default without overrides: the model's split for one token, 16
    /// for several.
    static func defaultSplit(modelSplit: Int, tokens: Int) -> Int {
        tokens == 1 ? modelSplit : 16
    }

    /// Inject rows per threadgroup of the wide launch at `split`.
    static func injectRowsPerGroup(split: Int) -> Int { split == 32 ? 2 : 4 }

    /// Row-blocks of per-lane qdot values the wide split stages (every SIMD
    /// group's share of the down or inject chains but the first one's), or
    /// nil where the chains do not split `split` ways or the staged values
    /// would pass 30 KB.
    static func wideStagedBlocks(
        hidden: Int, width: Int, downBits: Int, injectBits: Int, split: Int = 16
    ) -> Int? {
        guard wideSplitOverride ?? wideSplitEnabled, hidden.isMultiple(of: 512),
            split == 16 || split == 32
        else { return nil }
        let downBlock = packFactor(downBits) * 2 * 32
        let injectBlock = packFactor(injectBits) * 32
        guard width.isMultiple(of: downBlock * split), width.isMultiple(of: injectBlock * split)
        else { return nil }
        let downBlocks = width / downBlock
        let injectBlocks = width / injectBlock
        let staged = max(
            4 * (downBlocks - downBlocks / split),
            injectRowsPerGroup(split: split) * (injectBlocks - injectBlocks / split))
        return staged * 32 * 4 <= 30 * 1024 ? staged : nil
    }

    /// `DARKBLOOM_QWEN4_HC_TOKEN_MINOR=1` (experimental, off): folded
    /// multirow windows take the token-minor dispatch order of the
    /// sixteen-way split instead of token-major (the same bits). Off: two sd2
    /// sessions measured c8 1-2% faster without it.
    static let tokenMinorByEnvironment =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_TOKEN_MINOR"] == "1"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var tokenMinorOverride: Bool?
    static var tokenMinorEnabled: Bool { tokenMinorOverride ?? tokenMinorByEnvironment }

    private static let normHybridWideLock = NSLock()
    nonisolated(unsafe) private static var normHybridWideKernels: [Int: MLXFast.MLXFastKernel] = [:]

    static func normHybridWideKernel(rows: Int, tokenMinor: Bool = false) -> MLXFast.MLXFastKernel {
        normHybridWideLock.withLock {
            let key = rows * 2 + (tokenMinor ? 1 : 0)
            if let kernel = normHybridWideKernels[key] { return kernel }
            let source = qwen4HCNormHybridWideOrderedSource(rows: rows, tokenMinor: tokenMinor)
            let kernel = MLXFast.metalKernel(
                name: "qwen4_hc_norm_hybrid_w16_r\(rows)\(tokenMinor ? "_tm" : "")",
                inputNames: [
                    "hyper", "branch", "inject", "weight", "eps", "inv", "down_w", "down_s",
                    "down_b", "inject_w", "inject_s", "inject_b",
                ],
                outputNames: ["hidden", "normed", "combined"],
                source: source,
                header: qwen4HCHybridHeader + qwen4HCNormHybridHeader,
                ensureRowContiguous: true)
            normHybridWideKernels[key] = kernel
            return kernel
        }
    }

    nonisolated(unsafe) private static var normHybridWideActKernels: [Int: MLXFast.MLXFastKernel?] =
        [:]

    /// `normHybridWideKernel` whose down-row writer also writes the row's
    /// up-mix input `act = silu(combined / hc)` (`actOnce`); nil where that
    /// source could not be derived.
    static func normHybridWideActKernel(rows: Int, tokenMinor: Bool = false) -> MLXFast
        .MLXFastKernel?
    {
        normHybridWideLock.withLock {
            let key = rows * 2 + (tokenMinor ? 1 : 0)
            if let kernel = normHybridWideActKernels[key] { return kernel }
            let kernel = qwen4HCNormHybridWideActSource(rows: rows, tokenMinor: tokenMinor).map {
                MLXFast.metalKernel(
                    name: "qwen4_hc_norm_hybrid_w16_act_r\(rows)\(tokenMinor ? "_tm" : "")",
                    inputNames: [
                        "hyper", "branch", "inject", "weight", "eps", "inv", "down_w", "down_s",
                        "down_b", "inject_w", "inject_s", "inject_b",
                    ],
                    outputNames: ["hidden", "normed", "combined", "act"],
                    source: $0,
                    header: qwen4HCHybridHeader + qwen4HCNormHybridHeader + qwen4HCActHeader,
                    ensureRowContiguous: true)
            }
            normHybridWideActKernels[key] = kernel
            return kernel
        }
    }

    nonisolated(unsafe) private static var normHybridFoldKernels: [Int: MLXFast.MLXFastKernel?] =
        [:]

    /// The folded wide launch (`Qwen4ExpHCFold`), token-major or token-minor,
    /// with or without the act writer; nil where the act source could not be
    /// derived.
    static func normHybridFoldKernel(rows: Int, tokenMinor: Bool, act: Bool)
        -> MLXFast.MLXFastKernel?
    {
        normHybridWideLock.withLock {
            let key = rows * 4 + (tokenMinor ? 1 : 0) + (act ? 2 : 0)
            if let kernel = normHybridFoldKernels[key] { return kernel }
            let source =
                act
                ? qwen4HCNormHybridWideActSource(rows: rows, tokenMinor: tokenMinor, fold: true)
                : qwen4HCNormHybridWideOrderedSource(rows: rows, tokenMinor: tokenMinor, fold: true)
            let kernel = source.map {
                MLXFast.metalKernel(
                    name: "qwen4_hc_norm_hybrid_fold\(act ? "_act" : "")_r\(rows)"
                        + (tokenMinor ? "_tm" : ""),
                    inputNames: [
                        "hyper", "branch", "inject", "weight", "eps", "inv", "down_w", "down_s",
                        "down_b", "inject_w", "inject_s", "inject_b",
                    ],
                    outputNames: ["hidden", "normed", "combined"] + (act ? ["act"] : []),
                    source: $0,
                    header: qwen4HCHybridHeader + qwen4HCNormHybridHeader + qwen4HCFoldHeader
                        + (act ? qwen4HCActHeader : ""),
                    ensureRowContiguous: true)
            }
            normHybridFoldKernels[key] = kernel
            return kernel
        }
    }

    private static let normHybridLock = NSLock()
    nonisolated(unsafe) private static var normHybridKernels: [Int: MLXFast.MLXFastKernel] = [:]

    static func normHybridKernel(rows: Int) -> MLXFast.MLXFastKernel {
        normHybridLock.withLock {
            if let kernel = normHybridKernels[rows] { return kernel }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_hc_norm_hybrid_split_r\(rows)",
                inputNames: [
                    "hyper", "branch", "inject", "weight", "eps", "inv", "down_w", "down_s",
                    "down_b", "inject_w", "inject_s", "inject_b",
                ],
                outputNames: ["hidden", "normed", "combined"],
                source: qwen4HCNormHybridSource(rows: rows),
                header: qwen4HCHybridHeader + qwen4HCNormHybridHeader,
                ensureRowContiguous: true)
            normHybridKernels[rows] = kernel
            return kernel
        }
    }
}

// MARK: - Act once: the up-mix input computed once in launch A

/// The up-mix input x = silu(mix / hc) (`hcu_input`: a bf16 divide, the
/// precise-exp sigmoid and a multiply, every step rounded to T) is a pure
/// function of one launch-A output value, so launch A's down-row writer can
/// store it once (`hca_activate`, the same ops) and the up-mix read it,
/// instead of every up-mix SIMD group recomputing all `rows` of them (2,048
/// SIMD groups a token at A3B). Calls of one token row keep today's two
/// launches verbatim; calls of two or more (MTP verify windows, folded
/// multirow rows) take it on `qwen4_moe`, once their up-mix grid (token
/// grouped, or tokens on grid z), with these banks' shapes and bits, has
/// matched the recomputing launches bit for bit on this GPU at model load
/// (`preCheckActOnce`); a kind without that verdict keeps recomputing. Kill:
/// DARKBLOOM_QWEN4_HC_ACT_ONCE=0.
extension Qwen4ExpHCFused {
    static let actOnceEnvironmentKey = "DARKBLOOM_QWEN4_HC_ACT_ONCE"

    static func actOnceEnabled(environment: [String: String]) -> Bool {
        let raw = environment[actOnceEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// `actOnceEnvironmentKey` as this process started with it.
    static let actOnceEnabledInProcess = actOnceEnabled(environment: Qwen4ExpEnvironment.snapshot)

    /// Whether a model of `modelType` opts its mixers in (`qwen4_moe`).
    static func actOnceApplies(modelType: String, enabled: Bool = actOnceEnabledInProcess) -> Bool {
        enabled && modelType.hasPrefix("qwen4_moe")
    }

    /// Tests and the self-check only: true forces the act-once launches where
    /// they apply, false the recomputing ones (nil: the plan and verdicts).
    @TaskLocal static var actOnceOverride: Bool?
    /// Tests only: every self-check reports a mismatch.
    @TaskLocal static var failActSelfCheckForTesting = false

    /// The up-mix grids act once serves: one threadgroup per column tile
    /// with every token's SIMD groups, or tokens on grid z.
    enum ActGrid: String, Sendable {
        case grouped
        case tokensOnZ = "tokens-on-z"
    }

    static func actGrid(tokens: Int, tokenGrouped: Bool?) -> ActGrid {
        Qwen4ExpHCHybrid.groups(tokens: tokens, override: tokenGrouped) ? .grouped : .tokensOnZ
    }

    /// A verdict's kind: the up-mix grid and every value that selects the
    /// launches' kernels (bank rows, hidden size, the three banks' bits and
    /// the up group size, the wide launch's split), so a mixer of other
    /// shapes in the same process never inherits a verdict.
    struct ActKind: Hashable, CustomStringConvertible {
        let grid: ActGrid
        let rows: Int
        let hidden: Int
        let downBits: Int
        let injectBits: Int
        let upBits: Int
        let upGroupSize: Int
        let split: Int

        var description: String {
            "\(grid.rawValue) r\(rows) h\(hidden) b\(downBits)/\(injectBits)/\(upBits)"
                + " g\(upGroupSize) split\(split)"
        }
    }

    static func actKind(
        _ plan: Plan, tokens: Int, tokenGrouped: Bool?, down: Linear, injection: Linear
    ) -> ActKind {
        ActKind(
            grid: actGrid(tokens: tokens, tokenGrouped: tokenGrouped), rows: plan.rows,
            hidden: plan.hidden, downBits: (down as? QuantizedLinear)?.bits ?? 0,
            injectBits: (injection as? QuantizedLinear)?.bits ?? 0, upBits: plan.up.bits,
            upGroupSize: plan.up.groupSize, split: hcSplit(for: plan, tokens: tokens))
    }

    private static let actLock = NSLock()
    nonisolated(unsafe) private static var actVerdicts: [ActKind: Bool] = [:]

    static func actVerdict(_ kind: ActKind) -> Bool? { actLock.withLock { actVerdicts[kind] } }

    /// Tests only: the verdicts of every kind on `grid` combined (nil: none).
    static func actVerdict(_ grid: ActGrid) -> Bool? {
        actLock.withLock {
            let found = actVerdicts.filter { $0.key.grid == grid }.map(\.value)
            return found.isEmpty ? nil : found.allSatisfy { $0 }
        }
    }

    /// Tests only: forget the verdicts.
    static func resetActVerdictsForTesting() { actLock.withLock { actVerdicts.removeAll() } }

    private static func recordActVerdict(_ kind: ActKind, _ ok: Bool) {
        actLock.withLock { actVerdicts[kind] = (actVerdicts[kind] ?? true) && ok }
    }

    /// Whether this call takes the act-once launches.
    static func actOnceWanted(
        _ plan: Plan, tokens: Int, tokenGrouped: Bool?, down: Linear, injection: Linear
    ) -> Bool {
        if let forced = actOnceOverride { return forced }
        guard plan.actOnce, tokens >= 2 else { return false }
        // Only a kind that passed its load-time self-check takes it; without
        // one (a model never prepared, other shapes) the call keeps
        // recomputing, the same bits, and nothing evaluates mid-graph.
        return actVerdict(
            actKind(
                plan, tokens: tokens, tokenGrouped: tokenGrouped, down: down, injection: injection))
            ?? false
    }

    /// The act-once and the recomputing launches on a fixed `[1, tokens, W]`
    /// probe with a pending injection: hidden, mixed and injection bit for bit.
    static func actSelfCheck(
        _ plan: Plan, tokens: Int, tokenGrouped: Bool?, norm: Qwen4ExpRMSNorm, down: Linear,
        injection: Linear
    ) -> Bool {
        if failActSelfCheckForTesting { return false }
        let width = plan.hcCount * plan.hidden
        let seed = UInt64(7_300 + tokens)
        let hyper = MLXRandom.normal([1, tokens, width], key: MLXRandom.key(seed)).asType(.bfloat16)
        let branch = MLXRandom.normal([1, tokens, plan.hidden], key: MLXRandom.key(seed + 1))
            .asType(.bfloat16)
        let inject =
            (sigmoid(MLXRandom.normal([1, tokens, plan.hcCount], key: MLXRandom.key(seed + 2)))
            * 2).asType(.bfloat16)
        func run(_ once: Bool) -> (MLXArray, MLXArray, MLXArray)? {
            $actOnceOverride.withValue(once) {
                apply(
                    plan, hyper: hyper, pending: (branch, inject), norm: norm, down: down,
                    injection: injection, tokenGrouped: tokenGrouped)
            }
        }
        let before = Qwen4ExpHCFusedInvocation.actSnapshot()
        guard let once = run(true), Qwen4ExpHCFusedInvocation.actSnapshot() == before + 1,
            let recomputed = run(false)
        else { return false }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(once.0, once.1, once.2, recomputed.0, recomputed.1, recomputed.2)
        for (a, b) in [(once.0, recomputed.0), (once.1, recomputed.1), (once.2, recomputed.2)] {
            guard a.shape == b.shape, a.dtype == b.dtype, a.dtype.size == 2 else { return false }
            let differing = notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                .asType(.int32).sum().item(Int.self)
            if differing != 0 { return false }
        }
        return true
    }

    /// Load-time self-checks of every up-mix grid act once serves: a verify
    /// window (3 tokens, grouped), folded multirow rows at the grouped limit
    /// (8) and past it (9, tokens on grid z). `plans(tokens, foldedRows)`
    /// gives the mixer's plan for a `[1, tokens, W]` call. Returns (probes
    /// checked, of them failed).
    static func preCheckActOnce(
        plans: (Int, Bool) -> Plan?, norm: Qwen4ExpRMSNorm, down: Linear, injection: Linear
    ) -> (checked: Int, failed: Int) {
        var checked = 0
        var failed = 0
        for (tokens, folded) in [
            (3, false), (8, true), (Qwen4ExpHCHybrid.maxGroupedTokens + 1, true),
        ] {
            guard let plan = plans(tokens, folded), plan.actOnce else { continue }
            let kind = actKind(
                plan, tokens: tokens, tokenGrouped: nil, down: down, injection: injection)
            let ok = actSelfCheck(
                plan, tokens: tokens, tokenGrouped: nil, norm: norm, down: down,
                injection: injection)
            recordActVerdict(kind, ok)
            checked += 1
            if !ok { failed += 1 }
            logAct(
                ok
                    ? "self-check ok (load) \(kind) T=\(tokens)"
                    : "self-check MISMATCH (load) \(kind) T=\(tokens): keeps recomputing")
        }
        return (checked, failed)
    }

    static func logAct(_ message: String) {
        FileHandle.standardError.write(Data(("[qwen4-hc-act-once] " + message + "\n").utf8))
    }
}

private let qwen4HCNormHybridHeader = """

    template <typename T, int N, int bits>
    inline float hc_load_vector_regs(const thread T* x, thread float* xt) {
        float sum = 0.0f;
        if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 16.0f;
                xt[i + 2] = x[i + 2] / 256.0f;
                xt[i + 3] = x[i + 3] / 4096.0f;
            }
        } else if (bits == 5) {
            for (int i = 0; i < N; i += 8) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3]
                    + x[i + 4] + x[i + 5] + x[i + 6] + x[i + 7];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 32.0f;
                xt[i + 2] = x[i + 2] / 4.0f;
                xt[i + 3] = x[i + 3] / 128.0f;
                xt[i + 4] = x[i + 4] / 16.0f;
                xt[i + 5] = x[i + 5] / 2.0f;
                xt[i + 6] = x[i + 6] / 64.0f;
                xt[i + 7] = x[i + 7] / 8.0f;
            }
        } else if (bits == 6) {
            for (int i = 0; i < N; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
        } else if (bits == 8) {
            for (int i = 0; i < N; i++) {
                sum += x[i];
                xt[i] = x[i];
            }
        }
        return sum;
    }

    /// Stream s, value j of the (pending-injected) hyper row: `qwen4_hc_norm`'s
    /// `hyper + branch * inject` in T.
    template <typename T, bool RES>
    inline T hc_stream_value(
        const device T* hyper_row, const device T* branch_row, const thread T* gates,
        int hidden, int s, int j) {
        if (RES) {
            T b = branch_row[j];
            T g = gates[s];
            T weighted = b * g;
            T h = hyper_row[s * hidden + j] + weighted;
            return h;
        }
        return hyper_row[s * hidden + j];
    }

    /// `qwen4_hc_norm`'s output value.
    template <typename T, typename WT>
    inline T hc_normed_value(T h, float r, const device WT* weight, int p) {
        float y = static_cast<float>(h);
        float scaled = y * r;
        float factor = 1.0f + static_cast<float>(weight[p]);
        float out = scaled * factor;
        return static_cast<T>(out);
    }
    """

/// `hcu_sigmoid` and `hcu_input`'s ops on a value: the up-mix input
/// silu(v / hc) in T, written once per down row by the act-once launch A.
let qwen4HCActHeader = """

    template <typename T>
    inline T hca_sigmoid(T x) {
        auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        return (x < 0) ? y : 1 - y;
    }

    template <typename T>
    inline T hca_activate(T value) {
        T scaled = value / T(4.0f);
        T gate = hca_sigmoid(scaled);
        T activated = scaled * gate;
        return activated;
    }
    """

/// `qwen4HCNormHybridWideSource` in token-major or token-minor dispatch order.
func qwen4HCNormHybridWideOrderedSource(rows: Int, tokenMinor: Bool, fold: Bool = false) -> String {
    let source =
        fold ? qwen4HCNormHybridFoldSource(rows: rows) : qwen4HCNormHybridWideSource(rows: rows)
    guard tokenMinor else { return source }
    return
        source
        .replacingOccurrences(
            of: "const uint tg = threadgroup_position_in_grid.y;",
            with: "const uint tg = threadgroup_position_in_grid.z;"
        )
        .replacingOccurrences(
            of: "const uint tok = threadgroup_position_in_grid.z;",
            with: "const uint tok = threadgroup_position_in_grid.y;")
}

/// The wide source whose down-row writer also stores `act` (the rounded down
/// value's silu(v / hc), `hca_activate`); nil unless that writer occurs
/// exactly once.
func qwen4HCNormHybridWideActSource(rows: Int, tokenMinor: Bool, fold: Bool = false) -> String? {
    let source = qwen4HCNormHybridWideOrderedSource(rows: rows, tokenMinor: tokenMinor, fold: fold)
    let writer = "if (lane == 0) combined[size_t(tok) * \(rows + 4) + out_row + row] = T(acc);"
    guard source.components(separatedBy: writer).count == 2 else { return nil }
    return source.replacingOccurrences(
        of: writer,
        with: """
            if (lane == 0) {
                const T value = T(acc);
                combined[size_t(tok) * \(rows + 4) + out_row + row] = value;
                act[size_t(tok) * \(rows) + out_row + row] = hca_activate(value);
            }
            """)
}

/// The fused norm + hybrid body with sixteen SIMD groups a threadgroup: one
/// 4-row down quad (or the 4 inject rows) per threadgroup, SIMD group j
/// computing the blocks [j·NB/16, (j+1)·NB/16) of the rows' lane chains, j = 0
/// adding the others' staged values after its own in block order. The
/// stream sums of squares: SIMD group j takes a quarter of stream j / 4's
/// virtual SIMD groups (`qwen4_hc_norm`'s lane order).
func qwen4HCNormHybridWideSource(rows: Int) -> String {
    """
    const uint tg = threadgroup_position_in_grid.y;
    const uint tok = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    constexpr int NSIMD = H / 128;
    constexpr int QUARTER_NSIMD = NSIMD / 4;
    constexpr int QUADS = \(rows / 4);
    // SPLIT SIMD groups a threadgroup (16 or 32) share each row's K blocks;
    // the inject rows run IRPT to a threadgroup (4 / IRPT threadgroups).
    constexpr int TPT = SPLIT * 32;
    const int irow0 = (int(tg) - QUADS) * IRPT;
    const device T* hyper_row = hyper + size_t(tok) * K;
    const device T* branch_row = branch + size_t(tok) * H;
    T inject_row[4];
    for (int s = 0; s < 4; ++s) {
        inject_row[s] = RESIDUAL ? T(inject[size_t(tok) * 4 + s]) : T(0);
    }
    threadgroup float hc_part[4 * NSIMD];
    threadgroup float staged_q[STAGED * 32];
    threadgroup float lead_q[4 * 32];
    threadgroup uint warm_sink[1];

    // WARM: touch this SIMD group's packed weight words before the norm so
    // the lines are cached when the qdots read them (one register; the
    // values and the arithmetic are unchanged).
    if (WARM) {
        uint warm = 0u;
        if (tg < uint(QUADS)) {
            constexpr int WPF = hc_pack_factor<DOWN_BITS>();
            constexpr int WBP = hc_bytes_per_pack<DOWN_BITS>();
            constexpr int WROW = K * WBP / WPF;
            constexpr int WBLOCK = WPF * 2 * 32;
            constexpr int WNQ = (K / WBLOCK) / SPLIT;
            for (int b = int(sg) * WNQ; b < (int(sg) + 1) * WNQ; ++b) {
                for (int row = 0; row < 4; ++row) {
                    const device uint8_t* wp = (const device uint8_t*)down_w
                        + (int(tg) * 4 + row) * WROW + int(lane) * 2 * WBP
                        + b * WBLOCK * WBP / WPF;
                    warm ^= uint(wp[0]);
                }
            }
        } else {
            constexpr int WPF = hc_pack_factor<INJECT_BITS>();
            constexpr int WBP = hc_bytes_per_pack<INJECT_BITS>();
            constexpr int WROW = K * WBP / WPF;
            constexpr int WBLOCK = WPF * 32;
            constexpr int WNE = (K / WBLOCK) / SPLIT;
            for (int b = int(sg) * WNE; b < (int(sg) + 1) * WNE; ++b) {
                for (int row = 0; row < IRPT; ++row) {
                    const device uint8_t* wp = (const device uint8_t*)inject_w
                        + (irow0 + row) * WROW + int(lane) * WBP + b * WBLOCK * WBP / WPF;
                    warm ^= uint(wp[0]);
                }
            }
        }
        if (lane == 0) {
            warm_sink[0] = warm;
        }
    }

    // The stream sums of squares: 16 SIMD groups, four a stream.
    if (sg < 16u) {
        const int s = int(sg) / 4;
        for (int vv = 0; vv < QUARTER_NSIMD; ++vv) {
            const int v = (int(sg) % 4) * QUARTER_NSIMD + vv;
            const int t = v * 32 + int(lane);
            float total = 0.0f;
            for (int i = 0; i < 4; ++i) {
                T h = hc_stream_value<T, RESIDUAL>(
                    hyper_row, branch_row, inject_row, H, s, t * 4 + i);
                float y = static_cast<float>(h);
                float sq = y * y;
                total = sq + total;
            }
            float partial = simd_sum(total);
            if (lane == 0) {
                hc_part[s * NSIMD + v] = partial;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r[4];
    for (int s = 0; s < 4; ++s) {
        float value = (lane < uint(NSIMD)) ? hc_part[s * NSIMD + int(lane)] : 0.0f;
        float sum = simd_sum(value);
        float mean = sum * inv[0];
        float shifted = mean + eps[0];
        r[s] = metal::precise::rsqrt(shifted);
    }

    constexpr int GROUPS = K / 64;

    if (tg < uint(QUADS)) {
        for (int p = int(tg) * TPT + int(tid); p < K; p += QUADS * TPT) {
            const int s = p / H;
            const int j = p - s * H;
            T h = hc_stream_value<T, RESIDUAL>(hyper_row, branch_row, inject_row, H, s, j);
            if (RESIDUAL) {
                hidden[size_t(tok) * K + p] = h;
            }
            normed[size_t(tok) * K + p] = hc_normed_value<T, WT>(h, r[s], weight, p);
        }

        constexpr int PF = hc_pack_factor<DOWN_BITS>();
        constexpr int BP = hc_bytes_per_pack<DOWN_BITS>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = 64 / VPT;
        constexpr int NB = K / BLOCK;
        constexpr int NQ = NB / SPLIT;
        const int out_row = int(tg) * 4;
        float result[4] = {0.0f};
        float xv[VPT];
        T xb[VPT];
        for (int b = int(sg) * NQ; b < (int(sg) + 1) * NQ; ++b) {
            const int k = b * BLOCK;
            const device uint8_t* wp = (const device uint8_t*)down_w
                + out_row * ROW_BYTES + int(lane) * PPT * BP + k * BP / PF;
            const device T* sp = down_s + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
            const device T* bp = down_b + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
            for (int i = 0; i < VPT; ++i) {
                const int p = k + int(lane) * VPT + i;
                const int s = p / H;
                T h = hc_stream_value<T, RESIDUAL>(
                    hyper_row, branch_row, inject_row, H, s, p - s * H);
                xb[i] = hc_normed_value<T, WT>(h, r[s], weight, p);
            }
            float sum = hc_load_vector_regs<T, VPT, DOWN_BITS>(xb, xv);
            for (int row = 0; row < 4; ++row) {
                if (sg == 0) {
                    result[row] += hc_qdot<VPT, DOWN_BITS>(
                        wp + row * ROW_BYTES,
                        xv,
                        float(sp[row * GROUPS]),
                        float(bp[row * GROUPS]),
                        sum);
                } else {
                    staged_q[(row * (NB - NQ) + (b - NQ)) * 32 + int(lane)] =
                        hc_qdot<VPT, DOWN_BITS>(
                            wp + row * ROW_BYTES,
                            xv,
                            float(sp[row * GROUPS]),
                            float(bp[row * GROUPS]),
                            sum);
                }
            }
        }
        // SIMD group 0's running lane chains; SIMD group r (r < 4) then
        // finishes row r with the staged blocks in block order.
        if (sg == 0) {
            for (int row = 0; row < 4; ++row) {
                lead_q[row * 32 + int(lane)] = result[row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 4) return;
        {
            const int row = int(sg);
            float acc = lead_q[row * 32 + int(lane)];
            for (int b = NQ; b < NB; ++b) {
                acc += staged_q[(row * (NB - NQ) + (b - NQ)) * 32 + int(lane)];
            }
            acc = simd_sum(acc);
            if (lane == 0) combined[size_t(tok) * \(rows + 4) + out_row + row] = T(acc);
        }
        return;
    }

    constexpr int IPF = hc_pack_factor<INJECT_BITS>();
    constexpr int IBP = hc_bytes_per_pack<INJECT_BITS>();
    constexpr int IROW_BYTES = K * IBP / IPF;
    constexpr int VPT = IPF;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = 64 / VPT;
    constexpr int NB = K / BLOCK;
    constexpr int NE = NB / SPLIT;
    float result[4] = {0.0f};
    float xv[VPT];
    T xb[VPT];
    for (int b = int(sg) * NE; b < (int(sg) + 1) * NE; ++b) {
        const int k = b * BLOCK;
        const device uint8_t* wp = (const device uint8_t*)inject_w
            + int(lane) * IBP + k * IBP / IPF;
        const device T* sp = inject_s + int(lane) / SCALE_STEP + k / 64;
        const device T* bp = inject_b + int(lane) / SCALE_STEP + k / 64;
        for (int i = 0; i < VPT; ++i) {
            const int p = k + int(lane) * VPT + i;
            const int s = p / H;
            T h = hc_stream_value<T, RESIDUAL>(
                hyper_row, branch_row, inject_row, H, s, p - s * H);
            xb[i] = hc_normed_value<T, WT>(h, r[s], weight, p);
        }
        float sum = hc_load_vector_regs<T, VPT, INJECT_BITS>(xb, xv);
        for (int row = 0; row < IRPT; ++row) {
            float q;
            if (b < NB - 1) {
                q = hc_qdot<VPT, INJECT_BITS>(
                    wp + (irow0 + row) * IROW_BYTES,
                    xv,
                    float(sp[(irow0 + row) * GROUPS]),
                    float(bp[(irow0 + row) * GROUPS]),
                    sum);
            } else {
                q = hc_qdot_safe<VPT, INJECT_BITS>(
                    wp + (irow0 + row) * IROW_BYTES,
                    xv,
                    float(sp[(irow0 + row) * GROUPS]),
                    float(bp[(irow0 + row) * GROUPS]),
                    sum);
            }
            if (sg == 0) {
                result[row] += q;
            } else {
                staged_q[(row * (NB - NE) + (b - NE)) * 32 + int(lane)] = q;
            }
        }
    }
    if (sg == 0) {
        for (int row = 0; row < IRPT; ++row) {
            lead_q[row * 32 + int(lane)] = result[row];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= uint(IRPT)) return;
    {
        const int row = int(sg);
        float acc = lead_q[row * 32 + int(lane)];
        for (int b = NE; b < NB; ++b) {
            acc += staged_q[(row * (NB - NE) + (b - NE)) * 32 + int(lane)];
        }
        acc = simd_sum(acc);
        if (lane == 0) combined[size_t(tok) * \(rows + 4) + \(rows) + irow0 + row] = T(acc);
    }
    """
}

/// The fused norm + split hybrid body for a `rows`-row down bank.
func qwen4HCNormHybridSource(rows: Int) -> String {
    """
    const uint tg = threadgroup_position_in_grid.y;
    const uint tok = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    constexpr int NSIMD = H / 128;
    constexpr int HALF_NSIMD = NSIMD / 2;
    constexpr int TILES = \(rows / 8);
    const device T* hyper_row = hyper + size_t(tok) * K;
    const device T* branch_row = branch + size_t(tok) * H;
    // The four injection gates (a small input MLX may bind in constant
    // memory), read once as the norm launch reads them.
    T inject_row[4];
    for (int s = 0; s < 4; ++s) {
        inject_row[s] = RESIDUAL ? T(inject[size_t(tok) * 4 + s]) : T(0);
    }
    threadgroup float hc_part[4 * NSIMD];
    threadgroup float staged_q[STAGED * 32];

    // 1. qwen4_hc_norm's sums of squares: SIMD group sg takes stream sg / 2,
    //    virtual SIMD groups [(sg % 2) * NSIMD / 2, ...); lane l plays thread
    //    32v + l of virtual SIMD group v.
    {
        const int s = int(sg) / 2;
        for (int vv = 0; vv < HALF_NSIMD; ++vv) {
            const int v = (int(sg) % 2) * HALF_NSIMD + vv;
            const int t = v * 32 + int(lane);
            float total = 0.0f;
            for (int i = 0; i < 4; ++i) {
                T h = hc_stream_value<T, RESIDUAL>(
                    hyper_row, branch_row, inject_row, H, s, t * 4 + i);
                float y = static_cast<float>(h);
                float sq = y * y;
                total = sq + total;
            }
            float partial = simd_sum(total);
            if (lane == 0) {
                hc_part[s * NSIMD + v] = partial;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r[4];
    for (int s = 0; s < 4; ++s) {
        float value = (lane < uint(NSIMD)) ? hc_part[s * NSIMD + int(lane)] : 0.0f;
        float sum = simd_sum(value);
        float mean = sum * inv[0];
        float shifted = mean + eps[0];
        r[s] = metal::precise::rsqrt(shifted);
    }

    constexpr int GROUPS = K / 64;

    if (tg < uint(TILES)) {
        // 2. This tile's share of the hidden and normed streams.
        for (int p = int(tg) * 256 + int(tid); p < K; p += TILES * 256) {
            const int s = p / H;
            const int j = p - s * H;
            T h = hc_stream_value<T, RESIDUAL>(hyper_row, branch_row, inject_row, H, s, j);
            if (RESIDUAL) {
                hidden[size_t(tok) * K + p] = h;
            }
            normed[size_t(tok) * K + p] = hc_normed_value<T, WT>(h, r[s], weight, p);
        }

        // 3. Down rows: quad rq (4 rows) of this tile; SIMD group sg takes
        //    the blocks [kq * NQ, (kq + 1) * NQ) of the quad's lane chains.
        constexpr int PF = hc_pack_factor<DOWN_BITS>();
        constexpr int BP = hc_bytes_per_pack<DOWN_BITS>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = 64 / VPT;
        constexpr int NB = K / BLOCK;
        constexpr int NQ = NB / 4;
        const int rq = int(sg) / 4;
        const int kq = int(sg) % 4;
        const int out_row = int(tg) * 8 + rq * 4;
        float result[4] = {0.0f};
        float xv[VPT];
        T xb[VPT];
        for (int b = kq * NQ; b < (kq + 1) * NQ; ++b) {
            const int k = b * BLOCK;
            const device uint8_t* wp = (const device uint8_t*)down_w
                + out_row * ROW_BYTES + int(lane) * PPT * BP + k * BP / PF;
            const device T* sp = down_s + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
            const device T* bp = down_b + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
            for (int i = 0; i < VPT; ++i) {
                const int p = k + int(lane) * VPT + i;
                const int s = p / H;
                T h = hc_stream_value<T, RESIDUAL>(
                    hyper_row, branch_row, inject_row, H, s, p - s * H);
                xb[i] = hc_normed_value<T, WT>(h, r[s], weight, p);
            }
            float sum = hc_load_vector_regs<T, VPT, DOWN_BITS>(xb, xv);
            for (int row = 0; row < 4; ++row) {
                if (kq == 0) {
                    result[row] += hc_qdot<VPT, DOWN_BITS>(
                        wp + row * ROW_BYTES,
                        xv,
                        float(sp[row * GROUPS]),
                        float(bp[row * GROUPS]),
                        sum);
                } else {
                    staged_q[((rq * 4 + row) * (NB - NQ) + (b - NQ)) * 32 + int(lane)] =
                        hc_qdot<VPT, DOWN_BITS>(
                            wp + row * ROW_BYTES,
                            xv,
                            float(sp[row * GROUPS]),
                            float(bp[row * GROUPS]),
                            sum);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kq != 0) return;
        for (int row = 0; row < 4; ++row) {
            for (int b = NQ; b < NB; ++b) {
                result[row] += staged_q[((rq * 4 + row) * (NB - NQ) + (b - NQ)) * 32 + int(lane)];
            }
            result[row] = simd_sum(result[row]);
            if (lane == 0) combined[size_t(tok) * \(rows + 4) + out_row + row] = T(result[row]);
        }
        return;
    }

    // 4. Inject rows (standalone N = 4 qmv): SIMD group sg takes the blocks
    //    [sg * NE, (sg + 1) * NE) of the 4 rows' lane chains.
    constexpr int IPF = hc_pack_factor<INJECT_BITS>();
    constexpr int IBP = hc_bytes_per_pack<INJECT_BITS>();
    constexpr int IROW_BYTES = K * IBP / IPF;
    constexpr int VPT = IPF;
    constexpr int BLOCK = VPT * 32;
    constexpr int SCALE_STEP = 64 / VPT;
    constexpr int NB = K / BLOCK;
    constexpr int NE = NB / 8;
    float result[4] = {0.0f};
    float xv[VPT];
    T xb[VPT];
    for (int b = int(sg) * NE; b < (int(sg) + 1) * NE; ++b) {
        const int k = b * BLOCK;
        const device uint8_t* wp = (const device uint8_t*)inject_w
            + int(lane) * IBP + k * IBP / IPF;
        const device T* sp = inject_s + int(lane) / SCALE_STEP + k / 64;
        const device T* bp = inject_b + int(lane) / SCALE_STEP + k / 64;
        for (int i = 0; i < VPT; ++i) {
            const int p = k + int(lane) * VPT + i;
            const int s = p / H;
            T h = hc_stream_value<T, RESIDUAL>(
                hyper_row, branch_row, inject_row, H, s, p - s * H);
            xb[i] = hc_normed_value<T, WT>(h, r[s], weight, p);
        }
        float sum = hc_load_vector_regs<T, VPT, INJECT_BITS>(xb, xv);
        for (int row = 0; row < 4; ++row) {
            float q;
            if (b < NB - 1) {
                q = hc_qdot<VPT, INJECT_BITS>(
                    wp + row * IROW_BYTES,
                    xv,
                    float(sp[row * GROUPS]),
                    float(bp[row * GROUPS]),
                    sum);
            } else {
                q = hc_qdot_safe<VPT, INJECT_BITS>(
                    wp + row * IROW_BYTES,
                    xv,
                    float(sp[row * GROUPS]),
                    float(bp[row * GROUPS]),
                    sum);
            }
            if (sg == 0) {
                result[row] += q;
            } else {
                staged_q[(row * (NB - NE) + (b - NE)) * 32 + int(lane)] = q;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (int row = 0; row < 4; ++row) {
        for (int b = NE; b < NB; ++b) {
            result[row] += staged_q[(row * (NB - NE) + (b - NE)) * 32 + int(lane)];
        }
        result[row] = simd_sum(result[row]);
        if (lane == 0) combined[size_t(tok) * \(rows + 4) + \(rows) + row] = T(result[row]);
    }
    """
}

private let tailHeader = """
    template <typename T>
    inline T hct_sigmoid(T x) {
        auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
        return (x < 0) ? y : 1 - y;
    }
    """

// Thread (c, tok): mixed[tok, c] from up and normed rows c + s·H, s < 4, in
// `qwen4_hc_upmix`'s epilogue order; threads c < 4 also write injection c.
private let tailSource = """
    const uint column = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    const device T* gates = up + size_t(tok) * 4 * H;
    const device T* streams = normed + size_t(tok) * 4 * H;
    T zero = T(0);
    T total = zero;
    for (int s = 0; s < 4; ++s) {
        T gate = hct_sigmoid(gates[column + s * H]);
        T product = gate * streams[column + s * H];
        T lifted = product + zero;
        total = s == 0 ? lifted : lifted + total;
    }
    T mean = total * T(0.25f);
    mixed[size_t(tok) * H + column] = mean;
    if (INJECT && column < 4) {
        T value = raw[size_t(tok) * 4 + column];
        T scaled = value / T(4.0f);
        T gate = hct_sigmoid(scaled);
        T doubled = T(2.0f) * gate;
        injection[size_t(tok) * 4 + column] = doubled;
    }
    """
// MARK: - Vectorized HC Fast Path + Multi-Token Upmix Tile (`qwen4_moe`)

extension Qwen4ExpHCFused {
    static let fastFlag = "MLXFAST_QWEN4_HC_FAST"
    static let fastEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[fastFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    @TaskLocal static var fastOverride: Bool?

    struct FastKind: Hashable {
        let downRows: Int
        let hidden: Int
        let hasInject: Bool
    }

    private struct FastNormLaunchKey: Hashable {
        let tokens: Int
        let dtype: DType
        let weightDType: DType
        let hidden: Int
        let width: Int
        let downOut: Int
        let residual: Bool
        let hasInject: Bool
    }

    private struct FastUpmixLaunchKey: Hashable {
        let tokens: Int
        let dtype: DType
        let hidden: Int
        let downOut: Int
    }

    private static let fastLock = NSLock()
    nonisolated(unsafe) private static var fastVerdicts: [FastKind: Bool] = [:]
    nonisolated(unsafe) private static var fastNormLaunchCache:
        [FastNormLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var fastUpmixLaunchCache:
        [FastUpmixLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    static func fastVerdict(_ kind: FastKind) -> Bool? {
        fastLock.withLock { fastVerdicts[kind] }
    }

    static func applyFast(
        _ plan: Plan, hyper: MLXArray, pending: (branch: MLXArray, injection: MLXArray)?,
        norm: Qwen4ExpRMSNorm, down: Linear, injection: Linear?, needInjection: Bool
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard isEnabled(), fastEnabled, fastOverride != false, twoLaunch, wideSplitEnabled,
            twoLaunchOverride == nil, wideSplitOverride == nil,
            hcSplitByEnvironment == nil, hcSplitOverride == nil,
            actOnceOverride == nil, Qwen4ExpHCFold.enabledOverride == nil,
            Qwen4ExpHCFoldRPT8.enabledOverride == nil, Qwen4ExpHCFoldRPT8.forced == nil,
            plan.fold, plan.foldRPT8, plan.hcCount == 4, plan.hidden == 2_048,
            hyper.ndim == 3, hyper.dim(0) == 1, (1 ... 4).contains(hyper.dim(1)),
            hyper.dtype == .bfloat16, hyper.dim(2) == 4 * plan.hidden,
            norm.groupSize == plan.hidden, norm.dimensions == 4 * plan.hidden,
            norm.weight.dtype == .bfloat16 || norm.weight.dtype == .float32,
            let downBank = down as? QuantizedLinear,
            ObjectIdentifier(type(of: downBank)) == ObjectIdentifier(QuantizedLinear.self),
            downBank.bias == nil, downBank.mode == .affine, downBank.bits == 8,
            downBank.groupSize == 64, downBank.weight.dtype == .uint32,
            downBank.scales.dtype == .bfloat16, let downBiases = downBank.biases,
            downBiases.dtype == .bfloat16,
            plan.up.bits == 8, plan.up.groupSize == 64, let upBiases = plan.up.biases
        else { return nil }
        let downOut = downBank.weight.dim(0)
        let width = 4 * plan.hidden
        guard downOut == 256,
            downBank.weight.shape == [downOut, width * 8 / 32],
            downBank.scales.shape == [downOut, width / 64],
            downBiases.shape == downBank.scales.shape
        else { return nil }
        let hasInject = injection != nil
        var injectWeight = downBank.weight
        var injectScales = downBank.scales
        var injectBiases = downBiases
        if let injection {
            guard let injBank = injection as? QuantizedLinear,
                ObjectIdentifier(type(of: injBank)) == ObjectIdentifier(QuantizedLinear.self),
                injBank.bias == nil, injBank.mode == .affine, injBank.bits == 8,
                injBank.groupSize == 64, injBank.weight.dtype == .uint32,
                injBank.scales.dtype == .bfloat16, let iBiases = injBank.biases,
                iBiases.dtype == .bfloat16,
                injBank.weight.shape == [4, width * 8 / 32],
                injBank.scales.shape == [4, width / 64],
                iBiases.shape == injBank.scales.shape
            else { return nil }
            injectWeight = injBank.weight
            injectScales = injBank.scales
            injectBiases = iBiases
        }
        let kind = FastKind(downRows: downOut, hidden: plan.hidden, hasInject: hasInject)
        if fastOverride != true {
            guard fastVerdict(kind) == true else { return nil }
        }

        let tokens = hyper.dim(1)
        let residual = pending != nil
        let branch = pending?.branch ?? hyper
        let inject = pending?.injection ?? hyper
        let inverse = scalar(Float(1.0 / Double(plan.hidden)), key: "inv\(plan.hidden)")
        let eps = scalar(norm.eps, key: "eps\(norm.eps.bitPattern)")
        let inputs = [
            hyper, branch, inject, norm.weight, eps, inverse,
            downBank.weight, downBank.scales, downBiases,
            injectWeight, injectScales, injectBiases,
        ]
        let normKey = FastNormLaunchKey(
            tokens: tokens, dtype: hyper.dtype, weightDType: norm.weight.dtype,
            hidden: plan.hidden, width: width, downOut: downOut,
            residual: residual, hasInject: hasInject)
        let normLaunch = fastLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let cached = fastNormLaunchCache[normKey] { return cached }
            let outShapes: [[Int]] = [
                residual ? [1, tokens, width] : [1],
                [1, tokens, width],
                [1, tokens, downOut],
                [1, tokens, hasInject ? 4 : 1],
            ]
            let outDTypes = [DType](repeating: hyper.dtype, count: 4)
            let built: MLXFast.MLXFastKernel.Launch
            if tokens == 1 {
                built = fastNormHybrid1Kernel.prepare(
                    template: [
                        ("T", hyper.dtype), ("WT", norm.weight.dtype),
                        ("H", plan.hidden), ("K", width), ("DOWN_OUT", downOut),
                        ("RESIDUAL", residual), ("HAS_INJECT", hasInject),
                    ],
                    grid: (1024, downOut / 2 + (hasInject ? 2 : 0), 1),
                    threadGroup: (1024, 1, 1),
                    outputShapes: outShapes,
                    outputDTypes: outDTypes)
            } else {
                // Token-major grid (TOKEN_MINOR = false) matches da1a25b's M5 Max layout.
                built = fastNormHybridWideKernel.prepare(
                    template: [
                        ("T", hyper.dtype), ("WT", norm.weight.dtype),
                        ("H", plan.hidden), ("K", width), ("DOWN_OUT", downOut),
                        ("RESIDUAL", residual), ("HAS_INJECT", hasInject),
                    ],
                    grid: (512, downOut / 8 + (hasInject ? 1 : 0), tokens),
                    threadGroup: (512, 1, 1),
                    outputShapes: outShapes,
                    outputDTypes: outDTypes)
            }
            if fastNormLaunchCache.count < launchCacheLimit {
                fastNormLaunchCache[normKey] = built
            }
            return built
        }
        let normOut = normLaunch(inputs)

        let upmixKey = FastUpmixLaunchKey(
            tokens: tokens, dtype: hyper.dtype, hidden: plan.hidden, downOut: downOut)
        let upmixLaunch = fastLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let cached = fastUpmixLaunchCache[upmixKey] { return cached }
            let built = fastUpmixKernel.prepare(
                template: [("T", hyper.dtype), ("H", plan.hidden), ("K_SIZE", downOut)],
                grid: (32, 2, plan.hidden / 4),
                threadGroup: (32, 2, 1),
                outputShapes: [[1, tokens, plan.hidden]],
                outputDTypes: [hyper.dtype])
            if fastUpmixLaunchCache.count < launchCacheLimit {
                fastUpmixLaunchCache[upmixKey] = built
            }
            return built
        }
        let mixedOut = upmixLaunch([normOut[1], normOut[2], plan.up.weight, plan.up.scales, upBiases])

        Qwen4ExpHCHybridInvocation.recordNative()
        Qwen4ExpHCFoldInvocation.record()
        if plan.foldRPT8 && tokens >= Qwen4ExpHCFoldRPT8.minTokens {
            Qwen4ExpHCFoldRPT8Invocation.record()
        }
        Qwen4ExpHCFusedInvocation.record()
        if tokens >= 2 { Qwen4ExpHCFusedInvocation.recordAct() }
        let hiddenOut = residual ? normOut[0] : hyper
        let injOut: MLXArray
        if hasInject {
            injOut = normOut[3]
        } else if needInjection {
            injOut = MLXArray.ones([1, tokens, 4], dtype: hyper.dtype)
        } else {
            injOut = normOut[3]
        }
        return (hiddenOut, mixedOut[0], injOut)
    }

    static func preCheckFast(
        norm: Qwen4ExpRMSNorm, down: Linear, up: Linear, injection: Linear,
        hcCount: Int, hiddenSize: Int
    ) -> (checked: Int, failed: Int) {
        guard isEnabled(), fastEnabled, hcCount == 4, hiddenSize == 2_048,
            let downBank = down as? QuantizedLinear, downBank.bits == 8, downBank.groupSize == 64,
            let upBank = up as? QuantizedLinear, upBank.bits == 8, upBank.groupSize == 64
        else { return (0, 0) }
        let downOut = downBank.weight.dim(0)
        let width = hcCount * hiddenSize
        let kind = FastKind(downRows: downOut, hidden: hiddenSize, hasInject: true)
        let plan = Plan(
            rows: downOut, hidden: hiddenSize, hcCount: hcCount, up: upBank,
            packsPerThread: 2, windowLimit: maxTokens, wideSplit: 32, actOnce: true, fold: true,
            foldRPT8: true)
        var checked = 0
        var failed = 0
        var allOk = true
        for tokens in [1, 2, 3, 4] {
            let seed = UInt64(8_700 + tokens * 10 + 1)
            let hyper = (MLXRandom.normal([1, tokens, width], key: MLXRandom.key(seed)) * 3)
                .asType(.bfloat16)
            let branch = (MLXRandom.normal([1, tokens, hiddenSize], key: MLXRandom.key(seed + 1)) * 2)
                .asType(.bfloat16)
            let inject = (sigmoid(MLXRandom.normal([1, tokens, hcCount], key: MLXRandom.key(seed + 2))) * 2)
                .asType(.bfloat16)
            for residual in [false, true] {
                let pending: (MLXArray, MLXArray)? = residual ? (branch, inject) : nil
                guard
                    let fastOut = $fastOverride.withValue(true, operation: {
                        applyFast(
                            plan, hyper: hyper, pending: pending, norm: norm, down: down,
                            injection: injection, needInjection: true)
                    }),
                    let refOut = $fastOverride.withValue(false, operation: {
                        apply(
                            plan, hyper: hyper, pending: pending, norm: norm, down: down,
                            injection: injection)
                    })
                else {
                    allOk = false
                    continue
                }
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(fastOut.0, fastOut.1, fastOut.2, refOut.0, refOut.1, refOut.2)
                checked += 1
                let pairs = [(fastOut.0, refOut.0), (fastOut.1, refOut.1), (fastOut.2, refOut.2)]
                var matched = true
                for (a, b) in pairs {
                    guard a.shape == b.shape, a.dtype == b.dtype, a.dtype.size == 2 else {
                        matched = false
                        break
                    }
                    let diff = notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                        .asType(.int32).sum().item(Int.self)
                    if diff != 0 {
                        matched = false
                        break
                    }
                }
                if !matched {
                    failed += 1
                    allOk = false
                }
            }
        }
        if checked != 8 || failed != 0 { allOk = false }
        fastLock.withLock { fastVerdicts[kind] = allOk }
        return (checked, failed)
    }

    private static let fastNormHybrid1Kernel = MLXFast.metalKernel(
        name: "qwen4_hc_norm_hybrid_fast_1",
        inputNames: [
            "hyper", "branch", "inject", "weight", "eps", "inv",
            "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b",
        ],
        outputNames: ["hidden", "normed", "act", "inj_out"],
        source: """
            constexpr int NSIMD = H / 128;
            threadgroup float hc_part[4 * NSIMD];
            threadgroup float staged_q[124 * 32];
            threadgroup float lead_q[4 * 32];
            qwen4_hc_norm_hybrid_fast_body<T, WT, H, K, DOWN_OUT, RESIDUAL, HAS_INJECT, 32, 2, 2, true, false>(
                hyper, branch, inject, weight, eps[0], inv[0],
                down_w, down_s, down_b, inject_w, inject_s, inject_b,
                hidden, normed, act, inj_out,
                hc_part, staged_q, lead_q,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: qwen4HCHybridHeader + qwen4HCNormHybridHeader + qwen4HCActHeader + qwen4HCFastBodyHeader,
        ensureRowContiguous: true)

    private static let fastNormHybridWideKernel = MLXFast.metalKernel(
        name: "qwen4_hc_norm_hybrid_fast_w",
        inputNames: [
            "hyper", "branch", "inject", "weight", "eps", "inv",
            "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b",
        ],
        outputNames: ["hidden", "normed", "act", "inj_out"],
        source: """
            constexpr int NSIMD = H / 128;
            threadgroup float hc_part[4 * NSIMD];
            threadgroup float staged_q[240 * 32];
            threadgroup float lead_q[8 * 32];
            qwen4_hc_norm_hybrid_fast_body<T, WT, H, K, DOWN_OUT, RESIDUAL, HAS_INJECT, 16, 8, 4, false, false>(
                hyper, branch, inject, weight, eps[0], inv[0],
                down_w, down_s, down_b, inject_w, inject_s, inject_b,
                hidden, normed, act, inj_out,
                hc_part, staged_q, lead_q,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
            """,
        header: qwen4HCHybridHeader + qwen4HCNormHybridHeader + qwen4HCActHeader + qwen4HCFastBodyHeader,
        ensureRowContiguous: true)

    private static let fastUpmixKernel = MLXFast.metalKernel(
        name: "qwen4_hc_upmix_fast",
        inputNames: ["normed", "act", "w", "scales", "biases"],
        outputNames: ["mixed"],
        source: """
            const int toks = int(normed_shape[1]);
            const uint tg = threadgroup_position_in_grid.z;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (toks == 1) {
                hcu_tile_run<T, H, K_SIZE, 1>(normed, act, w, scales, biases, mixed, tg, sg, lane);
            } else if (toks == 2) {
                hcu_tile_run<T, H, K_SIZE, 2>(normed, act, w, scales, biases, mixed, tg, sg, lane);
            } else if (toks == 3) {
                hcu_tile_run<T, H, K_SIZE, 3>(normed, act, w, scales, biases, mixed, tg, sg, lane);
            } else if (toks == 4) {
                hcu_tile_run<T, H, K_SIZE, 4>(normed, act, w, scales, biases, mixed, tg, sg, lane);
            } else {
                hcu_tile_run_dyn<T, H, K_SIZE, 7>(toks, normed, act, w, scales, biases, mixed, tg, sg, lane);
            }
            """,
        header: upmixHeader + qwen4HCUpmixTileHeader,
        ensureRowContiguous: true)
}

private let qwen4HCFastBodyHeader = """
    inline float hc_qdot_8_vec(uint2 w2, const thread float* xt, float scale, float bias, float sum) {
        float accum = 0.0f;
        accum += xt[0] * float(w2.x & 0xffu);
        accum += xt[1] * float((w2.x >> 8) & 0xffu);
        accum += xt[2] * float((w2.x >> 16) & 0xffu);
        accum += xt[3] * float((w2.x >> 24) & 0xffu);
        accum += xt[4] * float(w2.y & 0xffu);
        accum += xt[5] * float((w2.y >> 8) & 0xffu);
        accum += xt[6] * float((w2.y >> 16) & 0xffu);
        accum += xt[7] * float((w2.y >> 24) & 0xffu);
        return scale * accum + sum * bias;
    }

    inline float hc_qdot_4_vec(uint w1, const thread float* xt, float scale, float bias, float sum) {
        float accum = 0.0f;
        accum += xt[0] * float(w1 & 0xffu);
        accum += xt[1] * float((w1 >> 8) & 0xffu);
        accum += xt[2] * float((w1 >> 16) & 0xffu);
        accum += xt[3] * float((w1 >> 24) & 0xffu);
        return scale * accum + sum * bias;
    }

    template <
        typename T, typename WT, int H, int K, int DOWN_OUT,
        bool RESIDUAL, bool HAS_INJECT,
        int SPLIT, int RPT, int IRPT, bool PFW, bool TOKEN_MINOR,
        typename InjPtr>
    inline void qwen4_hc_norm_hybrid_fast_body(
        const device T* hyper,
        const device T* branch,
        InjPtr inject,
        const device WT* weight,
        float eps_val,
        float inv_val,
        const device uint32_t* down_w,
        const device T* down_s,
        const device T* down_b,
        const device uint32_t* inject_w,
        const device T* inject_s,
        const device T* inject_b,
        device T* hidden,
        device T* normed,
        device T* act,
        device T* inj_out,
        threadgroup float* hc_part,
        threadgroup float* staged_q,
        threadgroup float* lead_q,
        uint3 tg_pos,
        uint sg,
        uint lane) {
        const uint tg = TOKEN_MINOR ? tg_pos.z : tg_pos.y;
        const uint tok = TOKEN_MINOR ? tg_pos.y : tg_pos.z;
        constexpr int NSIMD = H / 128;
        constexpr int QUADS = DOWN_OUT / RPT;
        const int irow0 = (int(tg) - QUADS) * IRPT;
        const device T* hyper_row = hyper + size_t(tok) * K;
        const device T* branch_row = branch + size_t(tok) * H;
        T inject_row[4];
        for (int s = 0; s < 4; ++s) {
            inject_row[s] = RESIDUAL ? T(inject[size_t(tok) * 4 + s]) : T(0);
        }
        constexpr int GROUPS = K / 64;

        if (tg < uint(QUADS)) {
            constexpr int VPT = 8;
            constexpr int BLOCK = VPT * 32;
            constexpr int SCALE_STEP = 64 / VPT;
            constexpr int NB = K / BLOCK;
            constexpr int NQ = NB / SPLIT;
            const int out_row = int(tg) * RPT;
            const int s = (int(sg) * NQ * BLOCK) / H;
            T hb[NQ][VPT];
            uint2 wq[PFW ? NQ : 1][PFW ? RPT : 1];
            float wsc[PFW ? NQ : 1][PFW ? RPT : 1];
            float wbi[PFW ? NQ : 1][PFW ? RPT : 1];
            for (int q = 0; q < NQ; ++q) {
                const int b = int(sg) * NQ + q;
                const int k = b * BLOCK;
                const int p0 = k + int(lane) * VPT;
                const int j0 = p0 - s * H;
                const device metal::vec<T, 4>* hp =
                    (const device metal::vec<T, 4>*)(hyper_row + size_t(s) * H + j0);
                const metal::vec<T, 4> h0 = hp[0];
                const metal::vec<T, 4> h1 = hp[1];
                if (RESIDUAL) {
                    const device metal::vec<T, 4>* bp =
                        (const device metal::vec<T, 4>*)(branch_row + j0);
                    const metal::vec<T, 4> b0 = bp[0];
                    const metal::vec<T, 4> b1 = bp[1];
                    const T g = inject_row[s];
                    for (int i = 0; i < 4; ++i) {
                        T w0 = b0[i] * g;
                        hb[q][i] = h0[i] + w0;
                        T w1 = b1[i] * g;
                        hb[q][4 + i] = h1[i] + w1;
                    }
                } else {
                    for (int i = 0; i < 4; ++i) {
                        hb[q][i] = h0[i];
                        hb[q][4 + i] = h1[i];
                    }
                }
                if (PFW) {
                    const device uint8_t* wp = (const device uint8_t*)down_w
                        + out_row * K + int(lane) * VPT + k;
                    const device T* sp = down_s + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
                    const device T* bp = down_b + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
                    for (int row = 0; row < RPT; ++row) {
                        wq[PFW ? q : 0][PFW ? row : 0] = *(const device uint2*)(wp + row * K);
                        wsc[PFW ? q : 0][PFW ? row : 0] = float(sp[row * GROUPS]);
                        wbi[PFW ? q : 0][PFW ? row : 0] = float(bp[row * GROUPS]);
                    }
                }
                float ta = 0.0f;
                float tb = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    float y = static_cast<float>(hb[q][i]);
                    float sq = y * y;
                    ta = sq + ta;
                }
                for (int i = 4; i < 8; ++i) {
                    float y = static_cast<float>(hb[q][i]);
                    float sq = y * y;
                    tb = sq + tb;
                }
                const int vb = 2 * (b % (H / BLOCK));
                for (int v = 0; v < 2; ++v) {
                    const ushort src = ushort(16 * v + int(lane) / 2);
                    const float a = simd_shuffle(ta, src);
                    const float c = simd_shuffle(tb, src);
                    const float partial = simd_sum((lane & 1u) == 0u ? a : c);
                    if (lane == 0) {
                        hc_part[s * NSIMD + vb + v] = partial;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float r;
            {
                float value = (lane < uint(NSIMD)) ? hc_part[s * NSIMD + int(lane)] : 0.0f;
                float sum = simd_sum(value);
                float mean = sum * inv_val;
                float shifted = mean + eps_val;
                r = metal::precise::rsqrt(shifted);
            }
            float result[RPT > 4 ? RPT : 4] = {0.0f};
            float xv[VPT];
            T xb[VPT];
            for (int q = 0; q < NQ; ++q) {
                const int b = int(sg) * NQ + q;
                const int k = b * BLOCK;
                const int p0 = k + int(lane) * VPT;
                const device metal::vec<WT, 4>* wp_norm =
                    (const device metal::vec<WT, 4>*)(weight + p0);
                const metal::vec<WT, 4> nw0 = wp_norm[0];
                const metal::vec<WT, 4> nw1 = wp_norm[1];
                for (int i = 0; i < 4; ++i) {
                    float y0 = static_cast<float>(hb[q][i]);
                    float f0 = 1.0f + static_cast<float>(nw0[i]);
                    xb[i] = static_cast<T>((y0 * r) * f0);
                    float y1 = static_cast<float>(hb[q][4 + i]);
                    float f1 = 1.0f + static_cast<float>(nw1[i]);
                    xb[4 + i] = static_cast<T>((y1 * r) * f1);
                }
                if (int(tg) == b % QUADS) {
                    if (RESIDUAL) {
                        device metal::vec<T, 4>* hdst =
                            (device metal::vec<T, 4>*)(hidden + size_t(tok) * K + p0);
                        hdst[0] = metal::vec<T, 4>(hb[q][0], hb[q][1], hb[q][2], hb[q][3]);
                        hdst[1] = metal::vec<T, 4>(hb[q][4], hb[q][5], hb[q][6], hb[q][7]);
                    }
                    device metal::vec<T, 4>* ndst =
                        (device metal::vec<T, 4>*)(normed + size_t(tok) * K + p0);
                    ndst[0] = metal::vec<T, 4>(xb[0], xb[1], xb[2], xb[3]);
                    ndst[1] = metal::vec<T, 4>(xb[4], xb[5], xb[6], xb[7]);
                }
                float sum = hc_load_vector_regs<T, VPT, 8>(xb, xv);
                const device uint8_t* wp = (const device uint8_t*)down_w
                    + out_row * K + int(lane) * VPT + k;
                const device T* sp = down_s + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
                const device T* bp = down_b + out_row * GROUPS + int(lane) / SCALE_STEP + k / 64;
                for (int row = 0; row < RPT; ++row) {
                    const float qv = PFW
                        ? hc_qdot_8_vec(
                              wq[PFW ? q : 0][PFW ? row : 0], xv, wsc[PFW ? q : 0][PFW ? row : 0],
                              wbi[PFW ? q : 0][PFW ? row : 0], sum)
                        : hc_qdot_8_vec(
                              *(const device uint2*)(wp + row * K), xv,
                              float(sp[row * GROUPS]), float(bp[row * GROUPS]), sum);
                    if (sg == 0) {
                        result[row] += qv;
                    } else {
                        staged_q[(row * (NB - NQ) + (b - NQ)) * 32 + int(lane)] = qv;
                    }
                }
            }
            if (sg == 0) {
                for (int row = 0; row < RPT; ++row) {
                    lead_q[row * 32 + int(lane)] = result[row];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg >= uint(RPT)) return;
            {
                const int row = int(sg);
                float acc = lead_q[row * 32 + int(lane)];
                for (int b = NQ; b < NB; ++b) {
                    acc += staged_q[(row * (NB - NQ) + (b - NQ)) * 32 + int(lane)];
                }
                acc = simd_sum(acc);
                if (lane == 0) {
                    act[size_t(tok) * DOWN_OUT + out_row + row] = hca_activate(T(acc));
                }
            }
            return;
        }

        if (!HAS_INJECT) return;

        constexpr int VPT = 4;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = 64 / VPT;
        constexpr int NB = K / BLOCK;
        constexpr int NE = NB / SPLIT;
        const int s = (int(sg) * NE * BLOCK) / H;
        T hb[NE][VPT];
        for (int e = 0; e < NE; ++e) {
            const int b = int(sg) * NE + e;
            const int k = b * BLOCK;
            const int p0 = k + int(lane) * VPT;
            const int j0 = p0 - s * H;
            const metal::vec<T, 4> h0 =
                *(const device metal::vec<T, 4>*)(hyper_row + size_t(s) * H + j0);
            float total = 0.0f;
            if (RESIDUAL) {
                const metal::vec<T, 4> b0 = *(const device metal::vec<T, 4>*)(branch_row + j0);
                const T g = inject_row[s];
                for (int i = 0; i < 4; ++i) {
                    T w0 = b0[i] * g;
                    hb[e][i] = h0[i] + w0;
                    float y = static_cast<float>(hb[e][i]);
                    float sq = y * y;
                    total = sq + total;
                }
            } else {
                for (int i = 0; i < 4; ++i) {
                    hb[e][i] = h0[i];
                    float y = static_cast<float>(hb[e][i]);
                    float sq = y * y;
                    total = sq + total;
                }
            }
            const float partial = simd_sum(total);
            if (lane == 0) {
                hc_part[s * NSIMD + (b % (H / BLOCK))] = partial;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float r;
        {
            float value = (lane < uint(NSIMD)) ? hc_part[s * NSIMD + int(lane)] : 0.0f;
            float sum = simd_sum(value);
            float mean = sum * inv_val;
            float shifted = mean + eps_val;
            r = metal::precise::rsqrt(shifted);
        }
        float result[4] = {0.0f};
        float xv[VPT];
        T xb[VPT];
        for (int e = 0; e < NE; ++e) {
            const int b = int(sg) * NE + e;
            const int k = b * BLOCK;
            const int p0 = k + int(lane) * VPT;
            const device uint8_t* wp = (const device uint8_t*)inject_w + int(lane) * VPT + k;
            const device T* sp = inject_s + int(lane) / SCALE_STEP + k / 64;
            const device T* bp = inject_b + int(lane) / SCALE_STEP + k / 64;
            const metal::vec<WT, 4> nw = *(const device metal::vec<WT, 4>*)(weight + p0);
            for (int i = 0; i < 4; ++i) {
                float y = static_cast<float>(hb[e][i]);
                float f = 1.0f + static_cast<float>(nw[i]);
                xb[i] = static_cast<T>((y * r) * f);
            }
            float sum = hc_load_vector_regs<T, VPT, 8>(xb, xv);
            for (int row = 0; row < IRPT; ++row) {
                const uint w1 = *(const device uint*)(wp + (irow0 + row) * K);
                const float q = hc_qdot_4_vec(
                    w1, xv, float(sp[(irow0 + row) * GROUPS]),
                    float(bp[(irow0 + row) * GROUPS]), sum);
                if (sg == 0) {
                    result[row] += q;
                } else {
                    staged_q[(row * (NB - NE) + (b - NE)) * 32 + int(lane)] = q;
                }
            }
        }
        if (sg == 0) {
            for (int row = 0; row < IRPT; ++row) {
                lead_q[row * 32 + int(lane)] = result[row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= uint(IRPT)) return;
        {
            const int row = int(sg);
            float acc = lead_q[row * 32 + int(lane)];
            for (int b = NE; b < NB; ++b) {
                acc += staged_q[(row * (NB - NE) + (b - NE)) * 32 + int(lane)];
            }
            acc = simd_sum(acc);
            if (lane == 0) {
                inj_out[size_t(tok) * 4 + irow0 + row] = T(2.0f) * hca_sigmoid(T(acc) / T(4.0f));
            }
        }
    }
    """

private let qwen4HCUpmixTileHeader = """
    template <typename T, int H, int K_SIZE, int TC>
    inline void hcu_tile_run(
        const device T* normed,
        const device T* act,
        const device uint32_t* w,
        const device T* scales,
        const device T* biases,
        device T* mixed,
        uint tg,
        uint sg,
        uint lane) {
        static_assert(K_SIZE == 256, "upmix tile expects K_SIZE == 256");
        const int col0 = (int(tg) * 2 + int(sg)) * 2;
        float xv[TC][8];
        float sums[TC];
        #pragma unroll
        for (int t = 0; t < TC; ++t) {
            const device metal::vec<T, 4>* ap =
                (const device metal::vec<T, 4>*)(act + size_t(t) * K_SIZE + int(lane) * 8);
            const metal::vec<T, 4> a0 = ap[0];
            const metal::vec<T, 4> a1 = ap[1];
            float s = 0.0f;
            s += float(a0[0]);
            s += float(a0[1]);
            s += float(a0[2]);
            s += float(a0[3]);
            s += float(a1[0]);
            s += float(a1[1]);
            s += float(a1[2]);
            s += float(a1[3]);
            sums[t] = s;
            xv[t][0] = float(a0[0]);
            xv[t][1] = float(a0[1]);
            xv[t][2] = float(a0[2]);
            xv[t][3] = float(a0[3]);
            xv[t][4] = float(a1[0]);
            xv[t][5] = float(a1[1]);
            xv[t][6] = float(a1[2]);
            xv[t][7] = float(a1[3]);
        }
        T total[TC][2];
        for (int s = 0; s < 4; ++s) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = col0 + c + s * H;
                const uint2 w2 = *(const device uint2*)(
                    (const device uint8_t*)w + size_t(n) * K_SIZE + int(lane) * 8);
                const int gs_idx = n * (K_SIZE / 64) + int(lane) / 8;
                const float sc = float(scales[gs_idx]);
                const float bi = float(biases[gs_idx]);
                float wf[8];
                wf[0] = float(w2.x & 0xffu);
                wf[1] = float((w2.x >> 8) & 0xffu);
                wf[2] = float((w2.x >> 16) & 0xffu);
                wf[3] = float((w2.x >> 24) & 0xffu);
                wf[4] = float(w2.y & 0xffu);
                wf[5] = float((w2.y >> 8) & 0xffu);
                wf[6] = float((w2.y >> 16) & 0xffu);
                wf[7] = float((w2.y >> 24) & 0xffu);
                #pragma unroll
                for (int t = 0; t < TC; ++t) {
                    float accum = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        accum += xv[t][i] * wf[i];
                    }
                    const float dot = 0.0f + (sc * accum + sums[t] * bi);
                    const T up_v = T(simd_sum(dot));
                    if (lane == 0) {
                        const T stream_pre = normed[size_t(t) * (4 * H) + n];
                        const T gate = hcu_sigmoid(up_v);
                        const T product = gate * stream_pre;
                        const T lifted = product + T(0);
                        total[t][c] = (s == 0) ? lifted : (lifted + total[t][c]);
                    }
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < TC; ++t) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    mixed[size_t(t) * H + col0 + c] = total[t][c] * T(0.25f);
                }
            }
        }
    }

    template <typename T, int H, int K_SIZE, int TC_CAP>
    inline void hcu_tile_run_dyn(
        int toks,
        const device T* normed,
        const device T* act,
        const device uint32_t* w,
        const device T* scales,
        const device T* biases,
        device T* mixed,
        uint tg,
        uint sg,
        uint lane) {
        static_assert(K_SIZE == 256, "upmix tile expects K_SIZE == 256");
        const int col0 = (int(tg) * 2 + int(sg)) * 2;
        float xv[TC_CAP][8];
        float sums[TC_CAP];
        for (int t = 0; t < toks; ++t) {
            const device metal::vec<T, 4>* ap =
                (const device metal::vec<T, 4>*)(act + size_t(t) * K_SIZE + int(lane) * 8);
            const metal::vec<T, 4> a0 = ap[0];
            const metal::vec<T, 4> a1 = ap[1];
            float s = 0.0f;
            s += float(a0[0]);
            s += float(a0[1]);
            s += float(a0[2]);
            s += float(a0[3]);
            s += float(a1[0]);
            s += float(a1[1]);
            s += float(a1[2]);
            s += float(a1[3]);
            sums[t] = s;
            xv[t][0] = float(a0[0]);
            xv[t][1] = float(a0[1]);
            xv[t][2] = float(a0[2]);
            xv[t][3] = float(a0[3]);
            xv[t][4] = float(a1[0]);
            xv[t][5] = float(a1[1]);
            xv[t][6] = float(a1[2]);
            xv[t][7] = float(a1[3]);
        }
        T total[TC_CAP][2];
        for (int s = 0; s < 4; ++s) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int n = col0 + c + s * H;
                const uint2 w2 = *(const device uint2*)(
                    (const device uint8_t*)w + size_t(n) * K_SIZE + int(lane) * 8);
                const int gs_idx = n * (K_SIZE / 64) + int(lane) / 8;
                const float sc = float(scales[gs_idx]);
                const float bi = float(biases[gs_idx]);
                float wf[8];
                wf[0] = float(w2.x & 0xffu);
                wf[1] = float((w2.x >> 8) & 0xffu);
                wf[2] = float((w2.x >> 16) & 0xffu);
                wf[3] = float((w2.x >> 24) & 0xffu);
                wf[4] = float(w2.y & 0xffu);
                wf[5] = float((w2.y >> 8) & 0xffu);
                wf[6] = float((w2.y >> 16) & 0xffu);
                wf[7] = float((w2.y >> 24) & 0xffu);
                for (int t = 0; t < toks; ++t) {
                    float accum = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        accum += xv[t][i] * wf[i];
                    }
                    const float dot = 0.0f + (sc * accum + sums[t] * bi);
                    const T up_v = T(simd_sum(dot));
                    if (lane == 0) {
                        const T stream_pre = normed[size_t(t) * (4 * H) + n];
                        const T gate = hcu_sigmoid(up_v);
                        const T product = gate * stream_pre;
                        const T lifted = product + T(0);
                        total[t][c] = (s == 0) ? lifted : (lifted + total[t][c]);
                    }
                }
            }
        }
        if (lane == 0) {
            for (int t = 0; t < toks; ++t) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    mixed[size_t(t) * H + col0 + c] = total[t][c] * T(0.25f);
                }
            }
        }
    }
    """
