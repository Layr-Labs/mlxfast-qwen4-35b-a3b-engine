// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Hyper-connection mixer for decode and short MTP verify windows in two
// launches (three with DARKBLOOM_QWEN4_HC_TWO_LAUNCH=0 or when a checked
// Qwen4ExpHCWindow projection wins for this verify width) instead of the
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

    private struct UpmixLaunch {
        let original: MLXFast.MLXFastKernel.Launch
        var paired: MLXFast.MLXFastKernel.Launch?
    }

    nonisolated(unsafe) private static var upmixLaunchCache: [UpmixLaunchKey: UpmixLaunch] = [:]

    private static func upmixLaunch(
        _ plan: UpmixLaunchKey, kernel: MLXFast.MLXFastKernel, allowPair: Bool
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = upmixLaunchCache[plan] {
                if allowPair, let paired = cached.paired { return paired }
                return cached.original
            }
            let tokens = plan.tokens
            let launch = kernel.prepare(
                template: [
                    ("T", plan.dtype), ("BITS", plan.bits), ("GS", plan.groupSize),
                    ("K_SIZE", plan.rows), ("H", plan.hidden),
                    ("PACKS_PER_THREAD", plan.packsPerThread),
                ],
                grid: plan.grouped
                    ? (32, 2 * tokens * (plan.hidden / 2 + 1), 1)
                    : (32, 2 * (plan.hidden / 2 + 1), tokens),
                threadGroup: plan.grouped ? (32, 2 * tokens, 1) : (32, 2, 1),
                outputShapes: [[1, tokens, plan.hidden], [1, tokens, plan.hcCount]],
                outputDTypes: [plan.dtype, plan.dtype])
            if upmixLaunchCache.count < launchCacheLimit {
                upmixLaunchCache[plan] = UpmixLaunch(original: launch)
            }
            return launch
        }
    }

    private static let pairedUpmixKernel = MLXFast.metalKernel(
        name: "qwen4_hc_upmix_act_pair",
        inputNames: ["combined", "w", "scales", "biases", "normed", "act"],
        outputNames: ["mixed", "injection"],
        source: pairedUpmixSource, header: upmixHeader, ensureRowContiguous: true)

    /// Use three distinct real up banks. Time only launches whose two
    /// outputs matched bit for bit on every one of the three timed inputs.
    static func preCheckPairedUpmix(_ mixers: [Qwen4ExpGatedResidual]) {
        launchCacheLock.withLock {
            for key in upmixLaunchCache.keys { upmixLaunchCache[key]?.paired = nil }
        }
        let raw = Qwen4ExpEnvironment.snapshot["MLXFAST_QWEN4_HC_PAIRS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !["0", "false", "off", "no"].contains(raw ?? ""),
            Device.defaultDevice().deviceType == .gpu, mixers.count == 3,
            Qwen4ExpHyperConnectionCompile.isEnabled(), isEnabled(), twoLaunch,
            Qwen4ExpHCHybrid.isEnabled(), Qwen4ExpHCHybrid.tokenGrouped,
            let stock = groupedUpmixActKernel
        else { return }
        // The pair competes with the kernel `apply` selects: the lanes form
        // where its own check passed (`Qwen4ExpHCUpmixLanes`), else the stock.
        let original =
            Qwen4ExpHCUpmixLanes.verified
            ? (Qwen4ExpHCUpmixLanes.kernel(act: true, grouped: true) ?? stock) : stock
        for width in 2 ... 4 {
            let key = UpmixLaunchKey(
                kernel: ObjectIdentifier(original), tokens: width, hidden: 2048, hcCount: 4,
                rows: 256, dtype: .bfloat16, bits: 8, groupSize: 64, packsPerThread: 2,
                grouped: true)
            let selected = try? withError { error -> MLXFast.MLXFastKernel.Launch? in
                var samples = [[MLXArray]]()
                for (i, mixer) in mixers.enumerated() {
                    let seed = UInt64(8700 + width * 16 + 4 * i)
                    func sample(_ n: Int, _ offset: UInt64) -> MLXArray {
                        MLXRandom.normal([1, width, n], key: MLXRandom.key(seed + offset))
                            .asType(.bfloat16)
                    }
                    let normed = sample(8192, 0)
                    try error.check()
                    guard let plan = mixer.fusedPlan(normed), plan.hidden == 2048,
                        plan.hcCount == 4, plan.rows == 256, plan.packsPerThread == 2,
                        plan.up.bits == 8, plan.up.groupSize == 64, let biases = plan.up.biases,
                        let injection = mixer.blockInjectWeight,
                        actOnceWanted(
                            plan, tokens: width, tokenGrouped: nil, down: mixer.inputMixWeightDown,
                            injection: injection)
                    else { return nil }
                    samples.append([
                        sample(260, 1), plan.up.weight, plan.up.scales, biases, normed, sample(256, 2),
                    ])
                }
                let reference = upmixLaunch(key, kernel: original, allowPair: false)
                let groups = 2 * ((width + 1) / 2)
                let candidate = pairedUpmixKernel.prepare(
                    template: [("T", DType.bfloat16), ("TOKENS", width)],
                    grid: (32, groups * 1025, 1), threadGroup: (32, groups, 1),
                    outputShapes: [[1, width, 2048], [1, width, 4]],
                    outputDTypes: [.bfloat16, .bfloat16])
                try error.check()
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                for inputs in samples {
                    let ref = reference(inputs)
                    let got = candidate(inputs)
                    try error.check()
                    guard ref.count == 2, got.count == 2, ref[0].shape == [1, width, 2048],
                        ref[1].shape == [1, width, 4]
                    else { return nil }
                    try checkedEval(ref, got)
                    for (a, b) in zip(ref, got) {
                        guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == .bfloat16
                        else { return nil }
                        let same = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                        try error.check()
                        try checkedEval(same)
                        guard same.item(Bool.self) else { return nil }
                    }
                }
                try error.check()
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "paired HC upmix rows=\(width)", outputs: 2
                ) { paired, i in
                    let out = (paired ? candidate : reference)(samples[i])
                    try error.check()
                    return out
                }
                return faster ? candidate : nil
            }
            if let selected { launchCacheLock.withLock { upmixLaunchCache[key]?.paired = selected } }
        }
    }

    /// The act-once up-mix with one column for every token of a verify window
    /// in a SIMD group (the window's activations loaded once per SIMD group)
    /// and the stream gates of every token on lanes side by side
    /// (`qwen4_hc_upmix_act_quad`). Every (token, column, stream) value keeps
    /// the grouped kernel's lane loads, qdot, block accumulation, simd_sum and
    /// rounding; lane 4t + s takes the gate and product of token t, stream s,
    /// and lane 4t adds the four products in the stream order. Checked bit for
    /// bit against the stock grouped kernel on three real up banks at load and
    /// used for three- and four-token windows (two-token windows keep the
    /// stream-gate lanes kernel).
    /// Kill: `DARKBLOOM_QWEN4_HC_UPMIX_QUAD=0`.
    static let quadUpmixEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_UPMIX_QUAD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// `DARKBLOOM_QWEN4_HC_UPMIX_READS_FIRST=0` keeps the quad's interleaved reads.
    private static let readsFirstUpmix = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_UPMIX_READS_FIRST")
    /// `DARKBLOOM_QWEN4_HC_UPMIX_WIDTHS=234`: the widths offered the quad launch.
    private static let quadUpmixWidths: [Int] = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_UPMIX_WIDTHS"] ?? "34"
        return (2 ... 4).filter { raw.contains(String($0)) }
    }()

    private static let quadUpmixKernel = MLXFast.metalKernel(
        name: "qwen4_hc_upmix_act_quad" + (readsFirstUpmix ? "_rf" : ""),
        inputNames: ["combined", "w", "scales", "biases", "normed", "act"],
        outputNames: ["mixed", "injection"],
        source: readsFirstUpmix ? laneSummedQuad ?? readsFirstUpmixSource : quadUpmixSource,
        header: readsFirstUpmix && laneSummedQuad != nil
            ? upmixHeader + Qwen4ExpLaneSums.header : upmixHeader,
        ensureRowContiguous: true)

    /// `readsFirstUpmixSource` with its closing `TOKENS x 4` sums taken by
    /// `Qwen4ExpLaneSums` (use `quad`): lane l < 16 receives
    /// `simd_sum(v[l])` directly (v[i] is zero past TOKENS x 4, and lanes 16
    /// and up gate only their own quads, which write nothing). The same bits;
    /// `preCheckQuadUpmix` compares every width with the current launch.
    private static let laneSummedQuad: String? = {
        guard Qwen4ExpLaneSums.on("quad") else { return nil }
        let summed = Qwen4ExpLaneSums.replacingMatches(
            readsFirstUpmixSource,
            #"T mine = T\(0\);\s*_Pragma\("clang loop unroll\(full\)"\)\s*"#
                + #"for \(int i = 0; i < TOKENS \* 4; \+\+i\) \{ const T up = T\(simd_sum\(v\[i\]\)\); mine = lane == uint\(i\) \? up : mine; \}\s*"#
                + #"v\[0\] = float\(mine\);"#,
            "v[0] = float(T(qwen4_lane_sum<16>(v, lane)));", count: 1)
        Qwen4ExpLaneSums.report("qwen4_hc_upmix_act_quad_rf", applied: summed != nil)
        return summed
    }()

    /// Widths (tokens) whose up-mix takes the quad launch.
    nonisolated(unsafe) private static var quadUpmixLaunches: [Int: MLXFast.MLXFastKernel.Launch] = [:]

    private static func quadUpmixLaunch(tokens: Int) -> MLXFast.MLXFastKernel.Launch? {
        launchCacheLock.withLock { quadUpmixLaunches[tokens] }
    }

    static func preCheckQuadUpmix(_ mixers: [Qwen4ExpGatedResidual]) {
        launchCacheLock.withLock { quadUpmixLaunches = [:] }
        guard quadUpmixEnabled, Device.defaultDevice().deviceType == .gpu, mixers.count == 3,
            Qwen4ExpHyperConnectionCompile.isEnabled(), isEnabled(), twoLaunch,
            Qwen4ExpHCHybrid.isEnabled(), Qwen4ExpHCHybrid.tokenGrouped,
            let original = groupedUpmixActKernel
        else { return }
        for width in quadUpmixWidths {
            let key = UpmixLaunchKey(
                kernel: ObjectIdentifier(original), tokens: width, hidden: 2048, hcCount: 4,
                rows: 256, dtype: .bfloat16, bits: 8, groupSize: 64, packsPerThread: 2,
                grouped: true)
            let selected = try? withError { error -> MLXFast.MLXFastKernel.Launch? in
                var samples = [[MLXArray]]()
                for (i, mixer) in mixers.enumerated() {
                    let seed = UInt64(9100 + width * 16 + 4 * i)
                    func sample(_ n: Int, _ offset: UInt64) -> MLXArray {
                        MLXRandom.normal([1, width, n], key: MLXRandom.key(seed + offset))
                            .asType(.bfloat16)
                    }
                    let normed = sample(8192, 0)
                    try error.check()
                    guard let plan = mixer.fusedPlan(normed), plan.hidden == 2048,
                        plan.hcCount == 4, plan.rows == 256, plan.packsPerThread == 2,
                        plan.up.bits == 8, plan.up.groupSize == 64, let biases = plan.up.biases,
                        let injection = mixer.blockInjectWeight,
                        actOnceWanted(
                            plan, tokens: width, tokenGrouped: nil, down: mixer.inputMixWeightDown,
                            injection: injection)
                    else { return nil }
                    samples.append([
                        sample(260, 1), plan.up.weight, plan.up.scales, biases, normed, sample(256, 2),
                    ])
                }
                let reference = upmixLaunch(key, kernel: original, allowPair: false)
                let candidate = quadUpmixKernel.prepare(
                    template: [("T", DType.bfloat16), ("TOKENS", width)],
                    grid: (32, 4 * 513, 1), threadGroup: (32, 4, 1),
                    outputShapes: [[1, width, 2048], [1, width, 4]],
                    outputDTypes: [.bfloat16, .bfloat16])
                try error.check()
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                for inputs in samples {
                    let ref = reference(inputs)
                    let got = candidate(inputs)
                    try error.check()
                    guard ref.count == 2, got.count == 2, ref[0].shape == [1, width, 2048],
                        ref[1].shape == [1, width, 4]
                    else { return nil }
                    try checkedEval(ref, got)
                    for (a, b) in zip(ref, got) {
                        guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == .bfloat16
                        else { return nil }
                        let same = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                        try error.check()
                        try checkedEval(same)
                        guard same.item(Bool.self) else { return nil }
                    }
                }
                try error.check()
                return candidate
            }
            let chosen = selected ?? nil
            if let chosen { launchCacheLock.withLock { quadUpmixLaunches[width] = chosen } }
            FileHandle.standardError.write(Data(
                "[qwen4-hc-upmix-quad] rows=\(width) \(chosen == nil ? "kept the current launch" : "bit-exact, selected")\n".utf8))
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

    static let shortHost: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["MLXFAST_QWEN4_HC_SHORT_HOST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    // All mixers in a short forward normally share these two numbers. Keep
    // just the last pair, indexed by exact Float bits. No parameter or
    // activation lives here. Acquire the original scalars outside the lock.
    private struct NormConstants {
        let hidden: Int
        let bits: UInt32
        let inverse: MLXArray
        let eps: MLXArray
    }
    nonisolated(unsafe) private static var lastNormConstants: NormConstants?

    private static func decodeConstants(hidden: Int, eps: Float, short: Bool)
        -> (MLXArray, MLXArray)
    {
        if short, let pair = scalarLock.withLock({ lastNormConstants }),
            pair.hidden == hidden, pair.bits == eps.bitPattern
        {
            return (pair.inverse, pair.eps)
        }
        let inverse = scalar(Float(1.0 / Double(hidden)), key: "inv\(hidden)")
        let epsilon = scalar(eps, key: "eps\(eps.bitPattern)")
        if short {
            let pair = NormConstants(
                hidden: hidden, bits: eps.bitPattern, inverse: inverse, eps: epsilon)
            scalarLock.withLock { lastNormConstants = pair }
        }
        return (inverse, epsilon)
    }

    /// `(hidden, mixed, injection)`. `pending` is the previous branch's
    /// injection; without it `hyper` is the stream itself.
    static func apply(
        _ plan: Plan, hyper: MLXArray, pending: (branch: MLXArray, injection: MLXArray)?,
        norm: Qwen4ExpRMSNorm, down: Linear, injection: Linear, tokenGrouped: Bool? = nil
    ) -> (MLXArray, MLXArray, MLXArray)? {
        let tokens = hyper.dim(1)
        let width = plan.hcCount * plan.hidden
        let (inverse, eps) = decodeConstants(
            hidden: plan.hidden, eps: norm.eps,
            short: shortHost && plan.windowLimit == maxTokens && (1 ... 4).contains(tokens))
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
            guard normOutputs.count == 2,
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
        let stockUpmixKernel = actKernel ?? (grouped ? groupedUpmixKernel : upmixKernel)
        let selectedUpmixKernel =
            Qwen4ExpHCUpmixLanes.verified && plan.up.bits == 8
            ? (Qwen4ExpHCUpmixLanes.kernel(act: actKernel != nil, grouped: grouped) ?? stockUpmixKernel)
            : stockUpmixKernel
        let upmixLaunch = Self.upmixLaunch(
            UpmixLaunchKey(
                kernel: ObjectIdentifier(selectedUpmixKernel), tokens: tokens, hidden: plan.hidden,
                hcCount: plan.hcCount, rows: plan.rows, dtype: hyper.dtype, bits: plan.up.bits,
                groupSize: plan.up.groupSize, packsPerThread: plan.packsPerThread, grouped: grouped),
            kernel: selectedUpmixKernel,
            allowPair: plan.windowLimit == maxTokens && actKernel != nil && grouped
                && tokenGrouped == nil && actOnceOverride == nil)
        // `preCheckQuadUpmix`: the quad launch where it won at load.
        let quad =
            actKernel != nil && grouped && plan.windowLimit == maxTokens && tokenGrouped == nil
                && actOnceOverride == nil && plan.hidden == 2048 && plan.hcCount == 4
                && plan.rows == 256 && plan.packsPerThread == 2 && plan.up.bits == 8
                && plan.up.groupSize == 64 && hyper.dtype == .bfloat16
            ? quadUpmixLaunch(tokens: tokens) : nil
        func upmix(_ combined: MLXArray) -> [MLXArray] {
            if let quad, let activated {
                let inputs = [combined, plan.up.weight, plan.up.scales, upBiases, normed, activated]
                // Both copied windows' up-mix in one launch (`preCheckPairUpmix8`).
                if let out = Qwen4ExpHCWindow.pairedUpmix(inputs) { return out }
                return quad(inputs)
            }
            if actKernel != nil, let activated {
                return upmixLaunch([
                    combined, plan.up.weight, plan.up.scales, upBiases, normed, activated,
                ])
            }
            return upmixLaunch([combined, plan.up.weight, plan.up.scales, upBiases, normed])
        }
        let combined = Qwen4ExpStageRepeat.chained("hc.b", combinedOut) { upmix($0).first ?? $0 }
        let mixed = upmix(combined)
        guard mixed.count == 2 else { return nil }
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
        if let pending, tokens >= 128, plan.hidden == 2048, plan.hcCount == 4,
            hyper.dtype == .bfloat16, pending.branch.dtype == .bfloat16,
            pending.injection.dtype == .bfloat16,
            let launch = sharedBranchLaunch(tokens: tokens, weight: norm.weight.dtype)
        {
            let outputs = launch([hyper, pending.branch, pending.injection, norm.weight, eps, inverse])
            return (outputs[0], outputs[1])
        }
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

    private struct SharedBranchKey: Hashable {
        let tokens: Int
        let weight: DType
    }

    nonisolated(unsafe) private static var sharedBranchWeight: DType?
    nonisolated(unsafe) private static var sharedBranchLaunches:
        [SharedBranchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var doubleInjectWeight: DType?
    nonisolated(unsafe) private static var normOnlyLaunches:
        [SharedBranchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var doubleInjectLaunches:
        [SharedBranchKey: MLXFast.MLXFastKernel.Launch] = [:]

    static let doubleInjectEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_PREFILL_DOUBLE_INJECT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static func canDoubleInject(tokens: Int, weight: DType) -> Bool {
        guard doubleInjectEnabled, tokens >= 128 else { return false }
        return launchCacheLock.withLock { doubleInjectWeight == weight }
    }

    private static func normOnlyLaunch(tokens: Int, weight: DType, probe: Bool = false)
        -> MLXFast.MLXFastKernel.Launch?
    {
        launchCacheLock.withLock {
            guard probe || doubleInjectWeight == weight else { return nil }
            let key = SharedBranchKey(tokens: tokens, weight: weight)
            if let cached = normOnlyLaunches[key] { return cached }
            let launch = sharedBranchNormOnlyKernel.prepare(
                template: [("T", DType.bfloat16), ("H", 2048)],
                grid: (512, 1, tokens), threadGroup: (512, 1, 1),
                outputShapes: [[1, tokens, 8192]],
                outputDTypes: [.bfloat16])
            if normOnlyLaunches.count < launchCacheLimit { normOnlyLaunches[key] = launch }
            return launch
        }
    }

    private static func doubleInjectLaunch(tokens: Int, weight: DType, probe: Bool = false)
        -> MLXFast.MLXFastKernel.Launch?
    {
        launchCacheLock.withLock {
            guard probe || doubleInjectWeight == weight else { return nil }
            let key = SharedBranchKey(tokens: tokens, weight: weight)
            if let cached = doubleInjectLaunches[key] { return cached }
            let launch = doubleInjectKernel.prepare(
                template: [("T", DType.bfloat16), ("H", 2048)],
                grid: (512, 1, tokens), threadGroup: (512, 1, 1),
                outputShapes: [[1, tokens, 8192], [1, tokens, 8192]],
                outputDTypes: [.bfloat16, .bfloat16])
            if doubleInjectLaunches.count < launchCacheLimit { doubleInjectLaunches[key] = launch }
            return launch
        }
    }

    /// Prefill attention-mixer norm skipping the 8 MiB `hidden` stream write;
    /// the same layer's MLP mixer applies both injections in `normalizeDoubleInject`.
    static func normalizeSkippingHidden(
        _ plan: PrefillPlan, hyper: MLXArray,
        pending: (branch: MLXArray, injection: MLXArray), norm: Qwen4ExpRMSNorm
    ) -> MLXArray? {
        let tokens = hyper.dim(1)
        guard doubleInjectEnabled, tokens >= 128, plan.hidden == 2048, plan.hcCount == 4,
            hyper.dtype == .bfloat16, pending.branch.dtype == .bfloat16,
            pending.injection.dtype == .bfloat16,
            let launch = normOnlyLaunch(tokens: tokens, weight: norm.weight.dtype)
        else { return nil }
        let inverse = scalar(Float(1.0 / Double(plan.hidden)), key: "inv\(plan.hidden)")
        let eps = scalar(norm.eps, key: "eps\(norm.eps.bitPattern)")
        return launch([hyper, pending.branch, pending.injection, norm.weight, eps, inverse]).first
    }

    /// Prefill MLP-mixer double injection (`T(T(h + T(b1*i1)) + T(b2*i2))`)
    /// writing the updated stream `hidden` and its RMS-normed output.
    static func normalizeDoubleInject(
        _ plan: PrefillPlan, hyper: MLXArray,
        first: (branch: MLXArray, injection: MLXArray),
        second: (branch: MLXArray, injection: MLXArray),
        norm: Qwen4ExpRMSNorm
    ) -> (MLXArray, MLXArray)? {
        let tokens = hyper.dim(1)
        guard doubleInjectEnabled, tokens >= 128, plan.hidden == 2048, plan.hcCount == 4,
            hyper.dtype == .bfloat16,
            first.branch.dtype == .bfloat16, first.injection.dtype == .bfloat16,
            second.branch.dtype == .bfloat16, second.injection.dtype == .bfloat16,
            let launch = doubleInjectLaunch(tokens: tokens, weight: norm.weight.dtype)
        else { return nil }
        let inverse = scalar(Float(1.0 / Double(plan.hidden)), key: "inv\(plan.hidden)")
        let eps = scalar(norm.eps, key: "eps\(norm.eps.bitPattern)")
        let outputs = launch([
            hyper, first.branch, first.injection, second.branch, second.injection,
            norm.weight, eps, inverse,
        ])
        guard outputs.count == 2 else { return nil }
        return (outputs[0], outputs[1])
    }

    /// Bitwise (0-ULP uint16) and timing self-check for skipping the attention
    /// mixer's 8 MiB `hidden` write on prompt layers without PLE.
    static func preCheckDoubleInject(_ norm: Qwen4ExpRMSNorm?) {
        launchCacheLock.withLock { doubleInjectWeight = nil }
        guard doubleInjectEnabled, isPrefillEnabled(),
            Qwen4ExpHyperConnectionCompile.residualFusionEnabled(),
            Device.defaultDevice().deviceType == .gpu, let norm, norm.dimensions == 8192,
            norm.groupSize == 2048, norm.weight.dtype == .bfloat16 || norm.weight.dtype == .float32
        else { return }
        let tokens = 512
        let wt = norm.weight.dtype
        let ok = (try? withError { error -> Bool in
            guard let n1 = normOnlyLaunch(tokens: tokens, weight: wt, probe: true),
                let n2 = doubleInjectLaunch(tokens: tokens, weight: wt, probe: true)
            else { return false }
            func sample(_ width: Int, _ seed: UInt64) -> MLXArray {
                MLXRandom.normal([1, tokens, width], key: MLXRandom.key(seed)).asType(.bfloat16)
            }
            let h = sample(8192, 8600)
            let b1 = sample(2048, 8601)
            let i1 = sample(4, 8602)
            let b2 = sample(2048, 8603)
            let i2 = sample(4, 8604)
            let eps = MLXArray([norm.eps])
            let inv = MLXArray([Float(1) / 2048])
            let plan = PrefillPlan(hidden: 2048, hcCount: 4)
            func baseline() -> [MLXArray] {
                let (h1, normed1) = normalize(plan, hyper: h, pending: (b1, i1), norm: norm)
                let (h2, normed2) = normalize(plan, hyper: h1, pending: (b2, i2), norm: norm)
                return [normed1, h2, normed2]
            }
            func candidate() -> [MLXArray] {
                guard let normed1 = n1([h, b1, i1, norm.weight, eps, inv]).first else { return [] }
                let step2 = n2([h, b1, i1, b2, i2, norm.weight, eps, inv])
                guard step2.count == 2 else { return [] }
                return [normed1, step2[0], step2[1]]
            }
            let ref = baseline()
            let got = candidate()
            try error.check()
            guard ref.count == 3, got.count == 3 else { return false }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(ref, got)
            for (a, b) in zip(ref, got) {
                guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == .bfloat16,
                    arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16)).item(Bool.self)
                else { return false }
            }
            let useDouble = try Qwen4ExpKernelChoice.preferAlternative(
                "double-inject residual norm", outputs: 3
            ) { alt, _ in alt ? candidate() : baseline() }
            try error.check()
            return useDouble
        }) ?? false
        launchCacheLock.withLock { doubleInjectWeight = ok ? wt : nil }
        let result = ok ? "selected" : "keeping the original norm"
        FileHandle.standardError.write(
            Data("[qwen4-hc-double-inject] load-time self-check: \(result)\n".utf8))
    }

    private static func sharedBranchLaunch(tokens: Int, weight: DType, probe: Bool = false)
        -> MLXFast.MLXFastKernel.Launch?
    {
        launchCacheLock.withLock {
            guard probe || sharedBranchWeight == weight else { return nil }
            let key = SharedBranchKey(tokens: tokens, weight: weight)
            if let cached = sharedBranchLaunches[key] { return cached }
            let launch = sharedBranchKernel.prepare(
                template: [("T", DType.bfloat16), ("H", 2048)],
                grid: (512, 1, tokens), threadGroup: (512, 1, 1),
                outputShapes: [[1, tokens, 8192], [1, tokens, 8192]],
                outputDTypes: [.bfloat16, .bfloat16])
            if sharedBranchLaunches.count < launchCacheLimit { sharedBranchLaunches[key] = launch }
            return launch
        }
    }

    /// Only the checked weight dtype uses the four-stream kernel. Smaller
    /// prompts keep one group per stream for parallelism.
    static func preCheckSharedBranch(_ norm: Qwen4ExpRMSNorm?) {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_PREFILL_SHARED_BRANCH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !["0", "false", "off", "no"].contains(raw ?? ""),
            isPrefillEnabled(), Qwen4ExpHyperConnectionCompile.residualFusionEnabled(),
            Qwen4ExpHCPrefillNax.available, let norm, norm.dimensions == 8192,
            norm.groupSize == 2048, norm.weight.dtype == .bfloat16 || norm.weight.dtype == .float32
        else { return }
        let tokens = 512
        let wt = norm.weight.dtype
        let ok = (try? withError { error -> Bool in
            guard let launch = sharedBranchLaunch(tokens: tokens, weight: wt, probe: true)
            else { return false }
            func sample(_ width: Int, _ seed: UInt64) -> MLXArray {
                MLXRandom.normal([1, tokens, width], key: MLXRandom.key(seed)).asType(.bfloat16)
            }
            let inputs = [
                sample(8192, 8500), sample(2048, 8501), sample(4, 8502), norm.weight,
                MLXArray([norm.eps]), MLXArray([Float(1) / 2048]),
            ]
            let original = normKernel.prepare(
                template: [("T", DType.bfloat16), ("WT", wt), ("H", 2048), ("RESIDUAL", true)],
                grid: (512, 4, tokens), threadGroup: (512, 1, 1),
                outputShapes: [[1, tokens, 8192], [1, tokens, 8192]],
                outputDTypes: [.bfloat16, .bfloat16])
            let ref = original(inputs)
            let got = launch(inputs)
            try error.check()
            guard ref.count == 2, got.count == 2 else { return false }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(ref, got)
            for (a, b) in zip(ref, got) {
                guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == .bfloat16,
                    arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16)).item(Bool.self)
                else { return false }
            }
            let useShared = try Qwen4ExpKernelChoice.preferAlternative(
                "shared residual norm", outputs: 2
            ) { shared, _ in (shared ? launch : original)(inputs) }
            try error.check()
            return useShared
        }) ?? false
        launchCacheLock.withLock { sharedBranchWeight = ok ? wt : nil }
        let result = ok ? "selected" : "keeping the original norm"
        FileHandle.standardError.write(Data("[qwen4-hc-shared-branch] load-time self-check: \(result)\n".utf8))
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

    private static let sharedBranchKernel = MLXFast.metalKernel(
        name: "qwen4_hc_prefill_shared_branch",
        inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv"],
        outputNames: ["hidden", "normed"],
        source: sharedBranchSource, header: "", ensureRowContiguous: true)

    private static let sharedBranchNormOnlyKernel = MLXFast.metalKernel(
        name: "qwen4_hc_prefill_shared_branch_norm_only",
        inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv"],
        outputNames: ["normed"],
        source: sharedBranchNormOnlySource, header: "", ensureRowContiguous: true)

    private static let doubleInjectKernel = MLXFast.metalKernel(
        name: "qwen4_hc_prefill_double_inject",
        inputNames: ["hyper", "branch1", "inject1", "branch2", "inject2", "weight", "eps", "inv"],
        outputNames: ["hidden", "normed"],
        source: doubleInjectSource, header: "", ensureRowContiguous: true)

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

    /// The stock up-mix kernel of a kind (`Qwen4ExpHCUpmixLanes.preCheck`).
    static func stockUpmixKernel(act: Bool, grouped: Bool) -> MLXFast.MLXFastKernel? {
        act ? (grouped ? groupedUpmixActKernel : upmixActKernel)
            : (grouped ? groupedUpmixKernel : upmixKernel)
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

// One threadgroup per token. Keep the four values of branch in registers
// across streams and repeat normSource's two reductions for each stream.
private let sharedBranchSource = """
    const uint lid = thread_position_in_threadgroup.x;
    const uint gid = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tok = threadgroup_position_in_grid.z;
    const size_t base = size_t(tok) * 4 * H + lid * 4;
    T b[4];
    float xs[4][4];
    threadgroup float partials[4 * 16];
    threadgroup float rms[4];
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 4; ++i) b[i] = branch[size_t(tok) * H + lid * 4 + i];
    _Pragma("clang loop unroll(full)")
    for (short s = 0; s < 4; ++s) {
        const size_t offset = base + s * H;
        T g = inject[tok * 4 + s];
        float total = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (short i = 0; i < 4; ++i) {
            T weighted = b[i] * g;
            T h = hyper[offset + i] + weighted;
            hidden[offset + i] = h;
            float y = static_cast<float>(h);
            xs[s][i] = y;
            float sq = y * y;
            total = sq + total;
        }
        float partial = simd_sum(total);
        if (lane == 0) partials[s * 16 + gid] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid < 4) {
        float value = lane < 16 ? partials[gid * 16 + lane] : 0.0f;
        float sum = simd_sum(value);
        if (lane == 0) {
            float mean = sum * inv[0];
            float shifted = mean + eps[0];
            rms[gid] = metal::precise::rsqrt(shifted);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (short s = 0; s < 4; ++s) {
        float r = rms[s];
        _Pragma("clang loop unroll(full)")
        for (short i = 0; i < 4; ++i) {
            float scaled = xs[s][i] * r;
            float factor = 1.0f + static_cast<float>(weight[s * H + lid * 4 + i]);
            float out = scaled * factor;
            normed[base + s * H + i] = static_cast<T>(out);
        }
    }
    """

// Same as `sharedBranchSource` without writing the intermediate 8 MiB `hidden`
// stream (consumed directly in registers by `doubleInjectSource`).
private let sharedBranchNormOnlySource = sharedBranchSource.replacingOccurrences(
    of: "hidden[offset + i] = h;\n", with: "")

// Two sequential BF16 injections in exact rounding order
// `T(T(hyper + T(b1 * g1)) + T(b2 * g2))`, writing the final stream + norm.
private let doubleInjectSource = """
    const uint lid = thread_position_in_threadgroup.x;
    const uint gid = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tok = threadgroup_position_in_grid.z;
    const size_t base = size_t(tok) * 4 * H + lid * 4;
    T b1[4];
    T b2[4];
    float xs[4][4];
    threadgroup float partials[4 * 16];
    threadgroup float rms[4];
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 4; ++i) {
        const size_t boff = size_t(tok) * H + lid * 4 + i;
        b1[i] = branch1[boff];
        b2[i] = branch2[boff];
    }
    _Pragma("clang loop unroll(full)")
    for (short s = 0; s < 4; ++s) {
        const size_t offset = base + s * H;
        T g1 = inject1[tok * 4 + s];
        T g2 = inject2[tok * 4 + s];
        float total = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (short i = 0; i < 4; ++i) {
            T w1 = b1[i] * g1;
            T h1 = hyper[offset + i] + w1;
            T w2 = b2[i] * g2;
            T h = h1 + w2;
            hidden[offset + i] = h;
            float y = static_cast<float>(h);
            xs[s][i] = y;
            float sq = y * y;
            total = sq + total;
        }
        float partial = simd_sum(total);
        if (lane == 0) partials[s * 16 + gid] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid < 4) {
        float value = lane < 16 ? partials[gid * 16 + lane] : 0.0f;
        float sum = simd_sum(value);
        if (lane == 0) {
            float mean = sum * inv[0];
            float shifted = mean + eps[0];
            rms[gid] = metal::precise::rsqrt(shifted);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (short s = 0; s < 4; ++s) {
        float r = rms[s];
        _Pragma("clang loop unroll(full)")
        for (short i = 0; i < 4; ++i) {
            float scaled = xs[s][i] * r;
            float factor = 1.0f + static_cast<float>(weight[s * H + lid * 4 + i]);
            float out = scaled * factor;
            normed[base + s * H + i] = static_cast<T>(out);
        }
    }
    """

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
let upmixHeader = """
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
let upmixSource = """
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
        injection: Linear, tokenGrouped: Bool?, act: Bool = false,
        observe: ((MLXFast.MLXFastKernel.Launch, [MLXArray]) -> Void)? = nil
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
            let inputs = [
                hyper, branch, inject, norm.weight, eps, inverse, bank.down.weight,
                bank.down.scales, downBiases, bank.injection.weight, bank.injection.scales,
                injectBiases,
            ]
            // Match the exact folded variant selected for this bank and window.
            // A measured winner can skip the original launch cache lookup.
            let eligible = residual && writesAct && hasFold && plan.windowLimit == maxTokens
                && plan.hidden == 2048 && bank.rows == 256 && plan.foldRPT8
                && foldRows == (tokens == 2 ? 4 : 8) && split == 16 && tokenGrouped == nil
            let window = eligible ? Qwen4ExpHCWindow.current : nil
            let matches = window?.tokens == tokens && window?.weightType == norm.weight.dtype
            if matches, let window, observe == nil {
                let result = window(inputs)
                if result.count == 4 {
                    Qwen4ExpHCHybridInvocation.recordNative()
                    return (result[0], result[1], result[2], result[3])
                }
            }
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
            if matches { observe?(launch, inputs) }
            let outputs = launch(inputs)
            guard outputs.count == (writesAct ? 4 : 3) else { return nil }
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
        guard outputs.count == 3 else { return nil }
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

/// `quadUpmixSource` with every weight, scale and bias read issued before the
/// first product, whole-word loads, and quad broadcasts for the last sum. The
/// same products, `simd_sum`s, roundings and order.
private let readsFirstUpmixSource = """
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (tg == 512) {
        if (sg == 0 && lane < TOKENS * 4) {
            T raw = combined[(lane / 4) * 260 + 256 + lane % 4];
            T scaled = raw / T(4.0f);
            T gate = hcu_sigmoid(scaled);
            injection[lane] = T(2.0f) * gate;
        }
        return;
    }
    const uint column = tg * 4 + sg;
    const uint lt = (lane / 4) % 4;
    const uint ls = lane % 4;
    // Every read first.
    uchar4 lo[4], hi[4];
    float scale[4], bias[4];
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < 4; ++s) {
        const uint row = column + s * 2048;
        const uint2 words = uint2(*(const device packed_uint2*)(w + row * 64 + lane * 2));
        lo[s] = as_type<uchar4>(words.x);
        hi[s] = as_type<uchar4>(words.y);
        scale[s] = float(scales[row * 4 + lane / 8]);
        bias[s] = float(biases[row * 4 + lane / 8]);
    }
    T stream_v = T(0);
    if (lt < uint(TOKENS)) stream_v = normed[lt * 8192 + column + ls * 2048];
    // v[4t + s]: this lane's term of token t, stream s.
    float v[16] = {};
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < TOKENS; ++t) {
        const device packed_ushort4* a = (const device packed_ushort4*)(act + t * 256 + lane * 8);
        const vec<T, 4> a0 = as_type<vec<T, 4>>(ushort4(a[0]));
        const vec<T, 4> a1 = as_type<vec<T, 4>>(ushort4(a[1]));
        float xv[8];
        float sum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) { sum += a0[i]; xv[i] = a0[i]; }
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) { sum += a1[i]; xv[4 + i] = a1[i]; }
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 4; ++s) {
            float accum = 0.0f;
            for (int i = 0; i < 4; ++i) accum += xv[i] * lo[s][i];
            for (int i = 0; i < 4; ++i) accum += xv[4 + i] * hi[s][i];
            v[t * 4 + s] = scale[s] * accum + sum * bias[s];
        }
    }
    T mine = T(0);
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < TOKENS * 4; ++i) { const T up = T(simd_sum(v[i])); mine = lane == uint(i) ? up : mine; }
    v[0] = float(mine);
    const T gate = hcu_sigmoid(T(v[0]));
    const T product = gate * stream_v;
    const T lifted = product + T(0);
    const float l1 = quad_broadcast(float(lifted), ushort(1));
    const float l2 = quad_broadcast(float(lifted), ushort(2));
    const float l3 = quad_broadcast(float(lifted), ushort(3));
    if (ls == 0 && lane < uint(TOKENS) * 4) {
        T total = lifted;
        total = T(l1) + total;
        total = T(l2) + total;
        total = T(l3) + total;
        mixed[lt * 2048 + column] = total * T(0.25f);
    }
    """

// W8 g64, K=256. Each SIMD group owns one column and every token of the window
// (TOKENS <= 4); lane 4t + s gates stream s of token t. Native uint words as in
// the paired kernel below.
private let quadUpmixSource = """
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (tg == 512) {
        if (sg == 0 && lane < TOKENS * 4) {
            T raw = combined[(lane / 4) * 260 + 256 + lane % 4];
            T scaled = raw / T(4.0f);
            T gate = hcu_sigmoid(scaled);
            T doubled = T(2.0f) * gate;
            injection[lane] = doubled;
        }
        return;
    }
    const uint column = tg * 4 + sg;
    float xv[TOKENS][8];
    float sum[TOKENS];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < TOKENS; ++t) {
        T xb[8];
        for (int i = 0; i < 8; ++i) xb[i] = act[t * 256 + lane * 8 + i];
        sum[t] = hcu_load_vector<T, 8, 8>(xb, xv[t]);
    }
    const uint lt = lane / 4;
    const uint ls = lane % 4;
    T stream_v = T(0);
    if (lane < uint(TOKENS * 4)) {
        stream_v = normed[lt * 8192 + column + ls * 2048];
    }
    T mine = T(0);
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < 4; ++s) {
        const uint row = column + s * 2048;
        const uint off = row * 64 + lane * 2;
        const uchar4 lo = as_type<uchar4>(w[off]);
        const uchar4 hi = as_type<uchar4>(w[off + 1]);
        const float scale = float(scales[row * 4 + lane / 8]);
        const float bias = float(biases[row * 4 + lane / 8]);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TOKENS; ++t) {
            // hcu_qdot<8, 8>, then the original one-block accumulation.
            float accum = 0.0f;
            for (int i = 0; i < 4; ++i) accum += xv[t][i] * lo[i];
            for (int i = 0; i < 4; ++i) accum += xv[t][4 + i] * hi[i];
            float result = 0.0f;
            result += scale * accum + sum[t] * bias;
            const T up = T(simd_sum(result));
            mine = (lt == uint(t) && ls == uint(s)) ? up : mine;
        }
    }
    // Lane 4t + s takes stream s of token t: its gate and product, then lane
    // 4t adds the four in the stream order.
    T gate = hcu_sigmoid(mine);
    T product = gate * stream_v;
    T lifted = product + T(0);
    const float l1 = simd_shuffle_down(float(lifted), ushort(1));
    const float l2 = simd_shuffle_down(float(lifted), ushort(2));
    const float l3 = simd_shuffle_down(float(lifted), ushort(3));
    if (ls == 0 && lt < uint(TOKENS)) {
        T total = lifted;
        total = T(l1) + total;
        total = T(l2) + total;
        total = T(l3) + total;
        mixed[lt * 2048 + column] = total * T(0.25f);
    }
    """

// W8 g64, K=256. Each SIMD group owns one column and up to two tokens.
// Read the two native uint words independently. A row-contiguous view can
// begin four bytes from a buffer boundary, so uint2* would over-align it.
private let pairedUpmixSource = """
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (tg == 1024) {
        if (sg == 0 && lane < TOKENS * 4) {
            T raw = combined[(lane / 4) * 260 + 256 + lane % 4];
            T scaled = raw / T(4.0f);
            T gate = hcu_sigmoid(scaled);
            T doubled = T(2.0f) * gate;
            injection[lane] = doubled;
        }
        return;
    }
    const uint column = tg * 2 + sg % 2;
    const uint first = (sg / 2) * 2;
    float xv[2][8];
    float sum[2];
    T up[2][4];
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < 2; ++t) {
        if (first + t >= TOKENS) continue;
        T xb[8];
        for (int i = 0; i < 8; ++i) xb[i] = act[(first + t) * 256 + lane * 8 + i];
        sum[t] = hcu_load_vector<T, 8, 8>(xb, xv[t]);
    }
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < 4; ++s) {
        const uint row = column + s * 2048;
        const uint off = row * 64 + lane * 2;
        const uchar4 lo = as_type<uchar4>(w[off]);
        const uchar4 hi = as_type<uchar4>(w[off + 1]);
        const float scale = float(scales[row * 4 + lane / 8]);
        const float bias = float(biases[row * 4 + lane / 8]);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < 2; ++t) {
            if (first + t >= TOKENS) continue;
            // hcu_qdot<8, 8>, then the original one-block accumulation.
            float accum = 0.0f;
            for (int i = 0; i < 4; ++i) accum += xv[t][i] * lo[i];
            for (int i = 0; i < 4; ++i) accum += xv[t][4 + i] * hi[i];
            float result = 0.0f;
            result += scale * accum + sum[t] * bias;
            up[t][s] = T(simd_sum(result));
        }
    }
    if (lane == 0) {
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < 2; ++t) {
            if (first + t >= TOKENS) continue;
            T zero = T(0);
            T total = zero;
            for (int s = 0; s < 4; ++s) {
                T gate = hcu_sigmoid(up[t][s]);
                T product = gate * normed[(first + t) * 8192 + column + s * 2048];
                T lifted = product + zero;
                total = s == 0 ? lifted : lifted + total;
            }
            mixed[(first + t) * 2048 + column] = total * T(0.25f);
        }
    }
    """

// W8 g64. Split each row over 16 SIMD groups. For each token, two
// down rows stage 2 x 31 lane vectors and one inject row stages 61.
// Reuse each packed weight fragment across tokens before advancing K.
private let windowProjectionStockHeader = """

    using namespace metal;
    template <typename T, int W, int N, int R>
    inline void hc_window_project(
        const device T* x, const device uint* w, const device T* scales,
        const device T* biases, device T* combined, device T* act,
        threadgroup float* partial, uint row0, uint sg, uint lane) {
        constexpr int blocks = 8192 / (32 * N);
        constexpr int step = blocks / 16;
        constexpr int pitch = blocks - step + 1;
        static_assert(W >= 2 && W <= 4 && R * pitch <= 62, "HC window staging");
        static_assert(alignof(packed_ushort4) == 2, "unaligned BF16 views");
        float lead[W * R] = {};
        for (int u = 0; u < step; ++u) {
            const uint b = sg * step + u;
            const uint col = (b * 32 + lane) * N;
            uchar4 q[R][N / 4];
            float s[R], bias[R];
            for (int r = 0; r < R; ++r) {
                const uint p = (row0 + r) * 8192 + col;
                for (int j = 0; j < N / 4; ++j) q[r][j] = as_type<uchar4>(w[p / 4 + j]);
                s[r] = float(scales[p / 64]);
                bias[r] = float(biases[p / 64]);
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < W; ++t) {
                const device packed_ushort4* a =
                    (const device packed_ushort4*)(x + t * 8192 + col);
                float4 xv[N / 4];
                float sum = 0.0f;
                for (int j = 0; j < N / 4; ++j) {
                    xv[j] = float4(as_type<vec<T, 4>>(ushort4(a[j])));
                    for (int k = 0; k < 4; ++k) sum += xv[j][k];
                }
                for (int r = 0; r < R; ++r) {
                    float dot = 0.0f;
                    for (int j = 0; j < N / 4; ++j) {
                        for (int k = 0; k < 4; ++k) dot += xv[j][k] * q[r][j][k];
                    }
                    const float value = s[r] * dot + sum * bias[r];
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
        // The lead contains blocks [0, step). Append individual block terms
        // in increasing K order before the one lane reduction, as in the fold.
        float acc = partial[sg * pitch * 32 + lane];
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

private let windowProjectionSource = """
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float partial[TOKENS * 62 * 32];
    // Give the four longer, 64-block chains the first group indices.
    if (tg < 4) {
        hc_window_project<T, TOKENS, 4, 1>(x, inject_w, inject_s, inject_b,
            combined, act, partial, tg, sg, lane);
    } else {
        hc_window_project<T, TOKENS, 8, 2>(x, down_w, down_s, down_b,
            combined, act, partial, 2 * (tg - 4), sg, lane);
    }
    """

/// `windowProjectionStockHeader` with each SIMD group's weight words, scales
/// and biases for all its blocks loaded before any block's arithmetic (one
/// memory round trip instead of `step`), and the staged reduction unrolled so
/// its threadgroup reads issue together. The same values in the same order.
/// Bench (us a launch, hc_norm, projection + 4 MB warm, up-mix):
/// 2 / 3 / 4 rows 16.99 / 18.08 / 19.76 -> 16.60 / 17.78 / 19.48; without
/// the warm 14.11 / 15.76 / 18.14 -> 13.45 / 15.20 / 17.26; outputs equal on
/// 80 banks. `Qwen4ExpHCWindow.choose` still compares every output with the
/// folded launch at load. Kill: `DARKBLOOM_QWEN4_HC_WINDOW_HOIST=0`.
enum Qwen4ExpHCWindowHoist {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_WINDOW_HOIST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static func source(_ stock: String) -> String? {
        let loads = """
                float lead[W * R] = {};
                for (int u = 0; u < step; ++u) {
                    const uint b = sg * step + u;
                    const uint col = (b * 32 + lane) * N;
                    uchar4 q[R][N / 4];
                    float s[R], bias[R];
                    for (int r = 0; r < R; ++r) {
                        const uint p = (row0 + r) * 8192 + col;
                        for (int j = 0; j < N / 4; ++j) q[r][j] = as_type<uchar4>(w[p / 4 + j]);
                        s[r] = float(scales[p / 64]);
                        bias[r] = float(biases[p / 64]);
                    }
            """
        let reduction = """
                for (int i = 1; i < pitch; ++i) acc += partial[(sg * pitch + i) * 32 + lane];
            """
        guard stock.components(separatedBy: loads).count == 2,
            stock.components(separatedBy: reduction).count == 2
        else { return nil }
        return stock.replacingOccurrences(
            of: loads,
            with: """
                    float lead[W * R] = {};
                    // Every block's weight words, scales and biases first: one memory round trip, not `step`.
                    uchar4 qa[step][R][N / 4];
                    float sa[step][R], ba[step][R];
                    _Pragma("clang loop unroll(full)")
                    for (int u = 0; u < step; ++u) {
                        const uint col = ((sg * step + u) * 32 + lane) * N;
                        for (int r = 0; r < R; ++r) {
                            const uint p = (row0 + r) * 8192 + col;
                            for (int j = 0; j < N / 4; ++j) qa[u][r][j] = as_type<uchar4>(w[p / 4 + j]);
                            sa[u][r] = float(scales[p / 64]);
                            ba[u][r] = float(biases[p / 64]);
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int u = 0; u < step; ++u) {
                        const uint b = sg * step + u;
                        const uint col = (b * 32 + lane) * N;
                        uchar4 q[R][N / 4];
                        float s[R], bias[R];
                        for (int r = 0; r < R; ++r) {
                            for (int j = 0; j < N / 4; ++j) q[r][j] = qa[u][r][j];
                            s[r] = sa[u][r];
                            bias[r] = ba[u][r];
                        }
                """
        ).replacingOccurrences(
            of: reduction,
            with: """
                    _Pragma("clang loop unroll(full)")
                    for (int i = 1; i < pitch; ++i) acc += partial[(sg * pitch + i) * 32 + lane];
                """)
    }
}

private let windowProjectionHeader =
    Qwen4ExpHCWindowHoist.enabled
    ? Qwen4ExpHCWindowHoist.source(windowProjectionStockHeader) ?? windowProjectionStockHeader
    : windowProjectionStockHeader

/// Only target verification may use a measured projection. The model retains
/// prepared launches for its device, never checkpoint tensors or probe inputs.
final class Qwen4ExpHCWindow: @unchecked Sendable {
    struct Window: Sendable {
        let tokens: Int
        let weightType: DType
        let norm: MLXFast.MLXFastKernel.Launch
        let project: MLXFast.MLXFastKernel.Launch
        /// Both windows of a copied pair in one launch each (`choosePair`).
        var pair: Pair? = nil

        func callAsFunction(_ x: [MLXArray]) -> [MLXArray] {
            if let out = Qwen4ExpHCWindow.paired(pair, x) { return out }
            let n = norm([x[0], x[1], x[2], x[3], x[4], x[5]])
            guard n.count == 2 else { return [] }
            let p = project([n[1], x[6], x[7], x[8], x[9], x[10], x[11]])
            guard p.count == 2 else { return [] }
            return [n[0], n[1], p[0], p[1]]
        }
    }

    @TaskLocal static var current: Window?
    private let lock = NSLock()
    private var generation: UInt = 0
    private var prepared: (device: Device, windows: [Int: Window])?

    // An explicit choice of split, grid or folded kernel always wins.
    private static var overridden: Bool {
        Qwen4ExpHCFused.actOnceOverride != nil || Qwen4ExpHCFused.twoLaunchOverride != nil
            || Qwen4ExpHCFused.wideSplitOverride != nil || Qwen4ExpHCFused.hcSplitOverride != nil
            || Qwen4ExpHCFused.tokenMinorOverride != nil || Qwen4ExpHCFoldRPT8.forced != nil
            || Qwen4ExpHCFold.enabledOverride != nil || Qwen4ExpHCFoldRPT8.enabledOverride != nil
    }

    func withWindow<R>(_ tokens: MLXArray, _ body: () -> R) -> R {
        guard tokens.ndim == 2, tokens.dim(0) == 1, (2 ... 4).contains(tokens.dim(1)),
            let ready = lock.withLock({ prepared }), let window = ready.windows[tokens.dim(1)],
            ready.device == Device.defaultDevice(), !Self.overridden
        else {
            if Self.current == nil { return body() }
            return Self.$current.withValue(nil, operation: body)
        }
        return Self.$current.withValue(window, operation: body)
    }

    func prepare(_ mixers: [Qwen4ExpGatedResidual]) {
        let current = lock.withLock {
            prepared = nil
            generation &+= 1
            return generation
        }
        let env = Qwen4ExpEnvironment.snapshot
        let raw = env["MLXFAST_QWEN4_HC_WINDOW"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let device = Device.defaultDevice()
        guard !["0", "false", "off", "no"].contains(raw ?? ""),
            device.deviceType == .gpu, mixers.count == 3, !Self.overridden,
            mixers.allSatisfy({ $0.hcFold && $0.hcFoldRPT8 && $0.hcActOnce }),
            env["DARKBLOOM_QWEN4_HC_TWO_LAUNCH"] == nil,
            env[Qwen4ExpHCFold.environmentKey] == nil,
            env[Qwen4ExpHCFoldRPT8.environmentKey] == nil,
            Qwen4ExpHyperConnectionCompile.isEnabled(),
            Qwen4ExpHyperConnectionCompile.residualFusionEnabled(),
            Qwen4ExpHCFused.isEnabled(), Qwen4ExpHCHybrid.isEnabled(),
            Qwen4ExpHCHybrid.tokenGrouped, Qwen4ExpHCFused.twoLaunch,
            Qwen4ExpHCFused.wideSplitEnabled, !Qwen4ExpHCFused.warmWeights,
            Qwen4ExpHCFused.hcSplitByEnvironment == nil,
            !Qwen4ExpHCFused.tokenMinorByEnvironment
        else { return }
        var windows = [Int: Window]()
        for width in 2 ... 4 { windows[width] = Self.choose(mixers, width) }
        lock.withLock {
            if generation == current { prepared = (device, windows) }
        }
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_hc_window_projection",
        inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        outputNames: ["combined", "act"], source: windowProjectionSource,
        header: qwen4HCActHeader + windowProjectionHeader,
        ensureRowContiguous: true)

    /// The window projection with `downRows` down rows a threadgroup. One row
    /// stages 31 vectors a token, less than an inject row's 61, so there an inject
    /// threadgroup takes one token and the threadgroup memory is halved.
    private static func smallProjection(tokens: Int, downRows: Int, shapes: [[Int]])
        -> MLXFast.MLXFastKernel.Launch?
    {
        let limit =
            "static_assert(W >= 2 && W <= 4 && R * pitch <= 62, \"HC window staging\");"
        guard windowProjectionHeader.components(separatedBy: limit).count == 2 else { return nil }
        let per = downRows == 1 ? 1 : tokens
        let injects = 4 * tokens / per
        let source = """
            const uint tg = threadgroup_position_in_grid.y;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            threadgroup float partial[\(tokens * downRows * 31) * 32];
            if (tg < \(injects)) {
                const uint token = tg / 4;
                hc_window_project<T, \(per), 4, 1>(x + token * 8192, inject_w, inject_s, inject_b,
                    combined + token * 260, act + token * 256, partial, tg % 4, sg, lane);
            } else {
                hc_window_project<T, \(tokens), 8, \(downRows)>(x, down_w, down_s, down_b,
                    combined, act, partial, \(downRows) * (tg - \(injects)), sg, lane);
            }
            """
        return MLXFast.metalKernel(
            name: "qwen4_hc_window_projection_t\(tokens)_r\(downRows)",
            inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
            outputNames: ["combined", "act"], source: source,
            header: qwen4HCActHeader
                + windowProjectionHeader.replacingOccurrences(
                    of: limit,
                    with: "static_assert(W >= 1 && W <= 4 && W * R * pitch <= 248, \"HC window staging\");"),
            ensureRowContiguous: true
        ).prepare(
            template: [("T", DType.bfloat16)],
            grid: (512, injects + 256 / downRows, 1), threadGroup: (512, 1, 1),
            outputShapes: shapes, outputDTypes: [.bfloat16, .bfloat16])
    }

    private static func choose(_ mixers: [Qwen4ExpGatedResidual], _ width: Int) -> Window? {
        try? withError { error -> Window? in
            let wt = mixers[0].hcNorm.weight.dtype
            let x = [1, width, 8192]
            let shapes = [x, x, [1, width, 260], [1, width, 256]]
            let trial = Window(
                tokens: width, weightType: wt,
                norm: Qwen4ExpHCFused.normKernel.prepare(
                    template: [("T", DType.bfloat16), ("WT", wt), ("H", 2048), ("RESIDUAL", true)],
                    grid: (512, 4, width), threadGroup: (512, 1, 1),
                    outputShapes: [x, x], outputDTypes: [.bfloat16, .bfloat16]),
                project: kernel.prepare(
                    template: [("T", DType.bfloat16), ("TOKENS", width)],
                    grid: (512, 132, 1), threadGroup: (512, 1, 1),
                    outputShapes: [shapes[2], shapes[3]], outputDTypes: [.bfloat16, .bfloat16]))
            try error.check()
            var samples = [(MLXFast.MLXFastKernel.Launch, [MLXArray])]()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (i, mixer) in mixers.enumerated() {
                let seed = UInt64(9400 + width * 16 + i * 4)
                func sample(_ n: Int, _ offset: UInt64) -> MLXArray {
                    MLXRandom.normal([1, width, n], key: MLXRandom.key(seed + offset))
                        .asType(.bfloat16)
                }
                let hyper = sample(8192, 0)
                try error.check()
                guard let plan = mixer.fusedPlan(hyper), let injection = mixer.blockInjectWeight,
                    Qwen4ExpHCFused.actOnceWanted(
                        plan, tokens: width, tokenGrouped: nil, down: mixer.inputMixWeightDown,
                        injection: injection)
                else { return nil }
                let norm = mixer.hcNorm
                let original = $current.withValue(trial) {
                    Qwen4ExpHCFused.normHybrid(
                        plan, hyper: hyper, branch: sample(2048, 1),
                        inject: (sigmoid(sample(4, 2)) * 2).asType(.bfloat16),
                        residual: true, norm: norm, eps: MLXArray([norm.eps]),
                        inverse: MLXArray([Float(1) / 2048]), down: mixer.inputMixWeightDown,
                        injection: injection, tokenGrouped: nil, act: true,
                        observe: { samples.append(($0, $1)) })
                }
                try error.check()
                guard samples.count == i + 1, let original, let act = original.act else { return nil }
                let ref = [original.hidden, original.normed, original.combined, act]
                let got = trial(samples[i].1)
                try error.check()
                guard got.count == 4 else { return nil }
                try checkedEval(ref, got)
                for j in 0 ..< 4 {
                    guard ref[j].shape == shapes[j], got[j].shape == shapes[j],
                        ref[j].dtype == .bfloat16, got[j].dtype == .bfloat16
                    else { return nil }
                    let same = arrayEqual(ref[j].view(dtype: .uint16), got[j].view(dtype: .uint16))
                    try error.check()
                    try checkedEval(same)
                    guard same.item(Bool.self) else { return nil }
                }
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "HC window projection rows=\(width)", outputs: 4
            ) { alternative, i in
                let (reference, inputs) = samples[i]
                let result = alternative ? trial(inputs) : reference(inputs)
                try error.check()
                return result
            }
            try error.check()
            guard faster else { return nil }
            var chosen = trial
            // An opt-in shape for two or three rows (`Qwen4ExpSmallRows`), against
            // the launch checked above and without a trial.
            if let downRows = Qwen4ExpSmallRows.mixerRows(rows: width) {
                let shaped = smallProjection(
                    tokens: width, downRows: downRows, shapes: [shapes[2], shapes[3]]
                ).map { Window(tokens: width, weightType: wt, norm: trial.norm, project: $0) }
                let same = Qwen4ExpSmallRows.passes {
                    guard let shaped else { return false }
                    for (_, x) in samples {
                        guard try Qwen4ExpSmallRows.same(shaped(x), trial(x)) else { return false }
                    }
                    return true
                }
                if same, let shaped { chosen = shaped }
                Qwen4ExpSmallRows.report("mixer projection rows=\(width) \(downRows)", same)
            }
            if width == 4 {
                // Its own error scope: a pair failure leaves the window on.
                chosen.pair = (try? withError { pairError in
                    try choosePair(trial, samples.map { $0.1 }, pairError)
                }) ?? nil
                FileHandle.standardError.write(
                    Data("[qwen4-hc-pair] attn_hc pair8 \(chosen.pair != nil ? "on" : "off")\n".utf8))
                FileHandle.standardError.write(
                    Data(
                        ("[qwen4-hc-pair] mlp_hc pair8 "
                            + "\(chosen.pair != nil && Qwen4ExpHCWindow.pairMLPEnabled ? "on" : "off")\n")
                            .utf8))
            }
            return chosen
        }
    }
}

// Both copied windows' `attn_hc` / `mlp_hc` norm and window projection in one
// launch each (`Qwen4ExpHCWindow.Pair`). Tokens 0-3 are window A's, 4-7 window
// B's, read from and written to each window's own arrays: no concatenation.
// Uses 8 SIMD groups (256 threads/TG), R=2 down rows (132 TGs total), 1x weight
// read across all 8 tokens (both down and inject), per-pass hoisted reads
// (`Qwen4ExpHCWindowHoist`), and 4 left-to-right K passes fitting in exactly
// 16,384 B (16 KiB) TGP for >=2 TG/core occupancy on M5 Max (down from 31.7 KiB).
// Every output preserves `hc_window_project`'s exact left-to-right K sum order.
private let windowPairProjectionHeader = """

    using namespace metal;
    template <typename T, int N, int R>
    inline void hc_pair_load(
        const device uint* w, const device T* scales, const device T* biases,
        uint row0, uint col, thread uchar4 (&q)[R][N / 4], thread float (&s)[R], thread float (&b)[R]) {
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R; ++r) {
            const uint pos = (row0 + uint(r)) * 8192u + col;
            if (N == 8) {
                const uint2 pw = uint2(*(const device packed_uint2*)(w + pos / 4u));
                q[r][0] = as_type<uchar4>(pw.x);
                q[r][1] = as_type<uchar4>(pw.y);
            } else {
                q[r][0] = as_type<uchar4>(w[pos / 4u]);
            }
            s[r] = float(scales[pos / 64u]);
            b[r] = float(biases[pos / 64u]);
        }
    }
    template <typename T, int N, int R, bool HOIST>
    inline void hc_window_project_pair(
        const device T* x, const device T* x2, const device uint* w,
        const device T* scales, const device T* biases, device T* combined,
        device T* combined2, device T* act, device T* act2,
        threadgroup float* partial, uint row0, uint sg, uint lane) {
        constexpr int PASSES = 4;
        constexpr int blocks = 8192 / (32 * N);
        constexpr int PBLOCKS = blocks / PASSES;
        constexpr int STEP = PBLOCKS / 8;
        constexpr int OUTS = 8 * R;
        constexpr int OWN = OUTS / 8;
        static_assert(OUTS * PBLOCKS == 128, "HC pair 16 KiB staging");
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need only scalar alignment");
        float acc[OWN];
        _Pragma("clang loop unroll(full)")
        for (int o = 0; o < OWN; ++o) acc[o] = 0.0f;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < PASSES; ++p) {
            if (p > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            uchar4 qa[HOIST ? STEP : 1][R][N / 4];
            float sa[HOIST ? STEP : 1][R], ba[HOIST ? STEP : 1][R];
            if (HOIST) {
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < STEP; ++u) {
                    const uint b = uint(p * PBLOCKS) + sg * uint(STEP) + uint(u);
                    hc_pair_load<T, N, R>(w, scales, biases, row0, (b * 32u + lane) * uint(N),
                                          qa[u], sa[u], ba[u]);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < STEP; ++u) {
                const uint local_b = sg * uint(STEP) + uint(u);
                const uint col = ((uint(p * PBLOCKS) + local_b) * 32u + lane) * uint(N);
                uchar4 q[R][N / 4];
                float s[R], bias[R];
                if (HOIST) {
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < R; ++r) {
                        for (int j = 0; j < N / 4; ++j) q[r][j] = qa[u][r][j];
                        s[r] = sa[u][r];
                        bias[r] = ba[u][r];
                    }
                } else {
                    hc_pair_load<T, N, R>(w, scales, biases, row0, col, q, s, bias);
                }
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < 8; ++t) {
                    const device T* xt = t < 4 ? x + uint(t) * 8192u : x2 + uint(t - 4) * 8192u;
                    const device packed_ushort4* a = (const device packed_ushort4*)(xt + col);
                    float4 xv[N / 4];
                    float sum = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < N / 4; ++j) {
                        xv[j] = float4(as_type<vec<T, 4>>(ushort4(a[j])));
                        for (int k = 0; k < 4; ++k) sum += xv[j][k];
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < R; ++r) {
                        float dot = 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < N / 4; ++j) {
                            for (int k = 0; k < 4; ++k) dot += xv[j][k] * q[r][j][k];
                        }
                        const float value = s[r] * dot + sum * bias[r];
                        partial[(uint(t * R + r) * uint(PBLOCKS) + local_b) * 32u + lane] = value;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int o = 0; o < OWN; ++o) {
                const uint out_idx = uint(o * 8) + sg;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < PBLOCKS; ++i) {
                    acc[o] += partial[(out_idx * uint(PBLOCKS) + uint(i)) * 32u + lane];
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int o = 0; o < OWN; ++o) {
            const float reduced = simd_sum(acc[o]);
            if (lane == 0u) {
                const uint out_idx = uint(o * 8) + sg;
                const uint token = out_idx / uint(R);
                const uint row = row0 + out_idx % uint(R);
                const T value = T(reduced);
                device T* c = token < 4u ? combined : combined2;
                device T* act_p = token < 4u ? act : act2;
                const uint tk = token & 3u;
                c[tk * 260u + (N == 8 ? 0u : 256u) + row] = value;
                if (N == 8) act_p[tk * 256u + row] = hca_activate(value);
            }
        }
    }
    """

// 4 inject threadgroups (all 8 tokens, 1x weight read) and 128 down
// threadgroups (R=2 rows, all 8 tokens, 1x weight read). 8 SGs (256 threads),
// staging 16 x 8 x 32 floats = 16,384 B (16 KiB exact).
private let windowPairProjectionSource = """
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float partial[16 * 8 * 32];
    if (tg < 4u) {
        hc_window_project_pair<T, 4, 1, HOIST>(x, x2, inject_w, inject_s, inject_b,
            combined, combined2, act, act2, partial, tg, sg, lane);
    } else {
        hc_window_project_pair<T, 8, 2, HOIST>(x, x2, down_w, down_s, down_b,
            combined, combined2, act, act2, partial, 2u * (tg - 4u), sg, lane);
    }
    """

/// `normSource` over eight tokens, 0-3 from window A's arrays and 4-7 from
/// window B's; nil if the stock text changed shape.
private let windowPairNormSource: String? = {
    let head = "const uint tok = threadgroup_position_in_grid.z;"
    let swaps = [
        ("hyper[", "hyper_p["), ("branch[", "branch_p["), ("inject[", "inject_p["),
        ("hidden[", "hidden_p["), ("normed[", "normed_p["),
    ]
    guard normSource.components(separatedBy: head).count == 2,
        swaps.allSatisfy({ normSource.contains($0.0) })
    else { return nil }
    var text = normSource
    for (from, to) in swaps { text = text.replacingOccurrences(of: from, with: to) }
    return text.replacingOccurrences(
        of: head,
        with: """
            const uint tok8 = threadgroup_position_in_grid.z;
                const uint tok = tok8 % 4;
                const bool second = tok8 >= 4;
                const auto hyper_p = second ? hyper2 : hyper;
                const auto branch_p = second ? branch2 : branch;
                const auto inject_p = second ? inject2 : inject;
                const auto hidden_p = second ? hidden2 : hidden;
                const auto normed_p = second ? normed2 : normed;
            """)
}()

/// `windowPairNormSource` that also writes `lsums[tok8][c]`: the sum of the
/// eight normed values `8c ..< 8c + 8` of that token, as the projection reads
/// them (BF16 to float) and in its order. Two threads hold eight values; the
/// right one continues the left one's sum. nil if the text changed shape.
private let windowPairNormSumsSource: String? = windowPairNormSource.flatMap { text in
    let tail = """
        for (int i = 0; i < 4; ++i) {
            float scaled = xs[i] * r;
            float factor = 1.0f + static_cast<float>(weight[stream * H + lid * 4 + i]);
            float out = scaled * factor;
            normed_p[base + i] = static_cast<T>(out);
        }
        """
    guard text.components(separatedBy: tail).count == 2 else { return nil }
    return text.replacingOccurrences(
        of: tail,
        with: """
            float rounded[4];
            for (int i = 0; i < 4; ++i) {
                float scaled = xs[i] * r;
                float factor = 1.0f + static_cast<float>(weight[stream * H + lid * 4 + i]);
                float out = scaled * factor;
                const T stored = static_cast<T>(out);
                normed_p[base + i] = stored;
                rounded[i] = static_cast<float>(stored);
            }
            {
                float sum = 0.0f;
                for (int i = 0; i < 4; ++i) sum += rounded[i];
                const float left = simd_shuffle_xor(sum, ushort(1));
                if ((lid & 1u) != 0u) {
                    float total = left;
                    for (int i = 0; i < 4; ++i) total += rounded[i];
                    lsums[tok8 * (4u * H / 8u) + (stream * H + lid * 4u) / 8u] = total;
                }
            }
            """)
}

// `hc_window_project_pair` with NSG SIMD groups and PB blocks a pass, one
// 16-byte activation load a token where `x` and `x2` are 16-byte aligned (WIDE), and
// each token's eight-value sums read from `xs` (`windowPairNormSumsSource`) on
// the down rows. Every lane still adds its blocks' terms in block order, pass
// by pass, before the one simd_sum: the same bits.
private let windowPairSumsProjectionHeader = """
    template <typename T, int N, int R, bool HOIST, int NSG, int PB, bool WIDE>
    inline void hc_window_project_sums(
        const device T* x, const device T* x2, const device float* xs, const device uint* w,
        const device T* scales, const device T* biases, device T* combined,
        device T* combined2, device T* act, device T* act2,
        threadgroup float* partial, uint row0, uint sg, uint lane) {
        constexpr int blocks = 8192 / (32 * N);
        constexpr int PBLOCKS = PB;
        constexpr int PASSES = blocks / PBLOCKS;
        constexpr int STEP = PBLOCKS / NSG;
        constexpr int OUTS = 8 * R;
        constexpr int OWN = OUTS / NSG;
        static_assert(STEP >= 1 && OWN >= 1 && PASSES * PBLOCKS == blocks && OWN * NSG == OUTS,
                      "HC pair sums geometry");
        static_assert(OUTS * PBLOCKS <= 128, "HC pair 16 KiB staging");
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "packed loads need only scalar alignment");
        float acc[OWN];
        _Pragma("clang loop unroll(full)")
        for (int o = 0; o < OWN; ++o) acc[o] = 0.0f;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < PASSES; ++p) {
            if (p > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            uchar4 qa[HOIST ? STEP : 1][R][N / 4];
            float sa[HOIST ? STEP : 1][R], ba[HOIST ? STEP : 1][R];
            if (HOIST) {
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < STEP; ++u) {
                    const uint b = uint(p * PBLOCKS) + sg * uint(STEP) + uint(u);
                    hc_pair_load<T, N, R>(w, scales, biases, row0, (b * 32u + lane) * uint(N),
                                          qa[u], sa[u], ba[u]);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < STEP; ++u) {
                const uint local_b = sg * uint(STEP) + uint(u);
                const uint col = ((uint(p * PBLOCKS) + local_b) * 32u + lane) * uint(N);
                uchar4 q[R][N / 4];
                float s[R], bias[R];
                if (HOIST) {
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < R; ++r) {
                        for (int j = 0; j < N / 4; ++j) q[r][j] = qa[u][r][j];
                        s[r] = sa[u][r];
                        bias[r] = ba[u][r];
                    }
                } else {
                    hc_pair_load<T, N, R>(w, scales, biases, row0, col, q, s, bias);
                }
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < 8; ++t) {
                    const device T* xt = t < 4 ? x + uint(t) * 8192u : x2 + uint(t - 4) * 8192u;
                    float4 xv[N / 4];
                    float sum = 0.0f;
                    if (N == 8) {
                        if (WIDE) {
                            const uint4 q4 = *(const device uint4*)(xt + col);
                            xv[0] = float4(as_type<vec<T, 4>>(q4.xy));
                            xv[N / 4 - 1] = float4(as_type<vec<T, 4>>(q4.zw));
                        } else {
                            const device packed_ushort4* a = (const device packed_ushort4*)(xt + col);
                            xv[0] = float4(as_type<vec<T, 4>>(ushort4(a[0])));
                            xv[N / 4 - 1] = float4(as_type<vec<T, 4>>(ushort4(a[N / 4 - 1])));
                        }
                        sum = xs[uint(t) * 1024u + col / 8u];
                    } else {
                        const device packed_ushort4* a = (const device packed_ushort4*)(xt + col);
                        xv[0] = float4(as_type<vec<T, 4>>(ushort4(a[0])));
                        for (int k = 0; k < 4; ++k) sum += xv[0][k];
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < R; ++r) {
                        float dot = 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < N / 4; ++j) {
                            for (int k = 0; k < 4; ++k) dot += xv[j][k] * q[r][j][k];
                        }
                        const float value = s[r] * dot + sum * bias[r];
                        partial[(uint(t * R + r) * uint(PBLOCKS) + local_b) * 32u + lane] = value;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int o = 0; o < OWN; ++o) {
                const uint out_idx = uint(o * NSG) + sg;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < PBLOCKS; ++i) {
                    acc[o] += partial[(out_idx * uint(PBLOCKS) + uint(i)) * 32u + lane];
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int o = 0; o < OWN; ++o) {
            const float reduced = simd_sum(acc[o]);
            if (lane == 0u) {
                const uint out_idx = uint(o * NSG) + sg;
                const uint token = out_idx / uint(R);
                const uint row = row0 + out_idx % uint(R);
                const T value = T(reduced);
                device T* c = token < 4u ? combined : combined2;
                device T* act_p = token < 4u ? act : act2;
                const uint tk = token & 3u;
                c[tk * 260u + (N == 8 ? 0u : 256u) + row] = value;
                if (N == 8) act_p[tk * 256u + row] = hca_activate(value);
            }
        }
    }
    """

// 4 SIMD groups (128 threads) a threadgroup, the same 132 threadgroups and
// 16 KiB staging: inject PB=16 (4 passes), down R=2 rows PB=8 (4 passes).
private let windowPairSumsProjectionSource = """
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float partial[16 * 8 * 32];
    if (tg < 4u) {
        hc_window_project_sums<T, 4, 1, HOIST, 4, 16, false>(x, x2, xs, inject_w, inject_s,
            inject_b, combined, combined2, act, act2, partial, tg, sg, lane);
    } else if (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(x2)) & 15ul) == 0) {
        hc_window_project_sums<T, 8, 2, HOIST, 4, 8, true>(x, x2, xs, down_w, down_s, down_b,
            combined, combined2, act, act2, partial, 2u * (tg - 4u), sg, lane);
    } else {
        hc_window_project_sums<T, 8, 2, HOIST, 4, 8, false>(x, x2, xs, down_w, down_s, down_b,
            combined, combined2, act, act2, partial, 2u * (tg - 4u), sg, lane);
    }
    """

extension Qwen4ExpHCWindow {
    /// Kill: `DARKBLOOM_QWEN4_MTP_PAIR_HC=0`.
    static let pairEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_HC"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Kill for the weight-reusing 16 KiB paired HC kernels:
    /// `DARKBLOOM_QWEN4_HC_PAIR_FIXED=0` keeps separate 4+4 launches.
    static let pairFixedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_PAIR_FIXED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Kill for the `mlp_hc` pair only: `DARKBLOOM_QWEN4_MTP_PAIR_HC_MLP=0`.
    static let pairMLPEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_HC_MLP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return pairEnabled && !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Hold `mlp_hc` for a pair only where the pair launches were chosen.
    static var pairsMLP: Bool { pairMLPEnabled && current?.pair != nil }

    /// One window's `mlp_hc` inputs, held by `cbv2ForwardDeferred` where the
    /// window's experts are held too, so that the caller can make both
    /// windows' `mlp_hc` calls side by side (`Qwen4ExpDecoderLayer.pairedMLPMixers`).
    /// `finish` is the rest of that forward: the expert input from the mixed rows.
    final class MixerHold {
        var inputs: (branch: MLXArray, hyper: MLXArray, inject: MLXArray)?
        var finish: ((_ mixed: MLXArray, _ fusedUp: MLXArray?) -> MLXArray)?
    }

    /// Window B's mixer inputs while A's runs, and B's outputs until B asks.
    final class PairSlot: @unchecked Sendable {
        let hyper: MLXArray
        let branch: MLXArray
        let inject: MLXArray
        var first: [MLXArray]?
        var second: [MLXArray]?
        var spent = false
        /// A's four window outputs from the pair launch (`paired`).
        var firstOut: [MLXArray]?
        /// B's up-mix inputs and outputs from the pair up-mix, until B asks.
        var up: (inputs: [MLXArray], out: [MLXArray])?
        var upSpent = false

        init(hyper: MLXArray, branch: MLXArray, inject: MLXArray) {
            (self.hyper, self.branch, self.inject) = (hyper, branch, inject)
        }
    }

    @TaskLocal static var pairSlot: PairSlot?

    /// `body` makes window A's then window B's `attn_hc` call; where the
    /// pair launches were checked at load both windows' norm and projection
    /// run in one launch each.
    static func pairing<R>(hyper: MLXArray, branch: MLXArray, inject: MLXArray, _ body: () -> R)
        -> R
    {
        guard pairEnabled, current?.pair != nil else { return body() }
        return $pairSlot.withValue(
            PairSlot(hyper: hyper, branch: branch, inject: inject), operation: body)
    }

    struct Pair: Sendable {
        let norm: MLXFast.MLXFastKernel.Launch
        let project: MLXFast.MLXFastKernel.Launch
        /// The norm also writing the eight-value sums, and the projection
        /// reading them (`qualifySums`); nil keeps `norm` and `project`.
        var sums: (
            norm: MLXFast.MLXFastKernel.Launch,
            normP2: MLXFast.MLXFastKernel.Launch?,
            project: MLXFast.MLXFastKernel.Launch,
            projectFactors: MLXFast.MLXFastKernel.Launch?
        )? = nil

        /// A's and B's twelve window inputs (same bank) -> each window's four.
        func callAsFunction(_ a: [MLXArray], _ b: [MLXArray]) -> ([MLXArray], [MLXArray])? {
            if let sums {
                let h0: MLXArray
                let n0: MLXArray
                let h1: MLXArray
                let n1: MLXArray
                let ls: MLXArray
                if let normP2 = sums.normP2 {
                    let p1 = sums.norm([a[0], a[1], a[2], b[0], b[1], b[2]])
                    guard p1.count == 3 else { return nil }
                    let p2 = normP2([p1[0], p1[1], a[3], a[4], a[5], p1[2]])
                    guard p2.count == 3 else { return nil }
                    (h0, h1, n0, n1, ls) = (p1[0], p1[1], p2[0], p2[1], p2[2])
                } else {
                    let n = sums.norm([a[0], a[1], a[2], a[3], a[4], a[5], b[0], b[1], b[2]])
                    guard n.count == 5 else { return nil }
                    (h0, n0, h1, n1, ls) = (n[0], n[1], n[2], n[3], n[4])
                }
                let p: [MLXArray]
                if let projF = sums.projectFactors {
                    let downF = Qwen4ExpHCWindow.cachedProjFactors(
                        for: a[6], scales: a[7], biases: a[8])
                    let injF = Qwen4ExpHCWindow.cachedProjFactors(
                        for: a[9], scales: a[10], biases: a[11])
                    p = projF([n0, n1, ls, a[6], downF, a[9], injF])
                } else {
                    p = sums.project([n0, n1, ls, a[6], a[7], a[8], a[9], a[10], a[11]])
                }
                guard p.count == 4 else { return nil }
                return ([h0, n0, p[0], p[1]], [h1, n1, p[2], p[3]])
            }
            let n = norm([a[0], a[1], a[2], a[3], a[4], a[5], b[0], b[1], b[2]])
            guard n.count == 4 else { return nil }
            let p = project([n[1], n[3], a[6], a[7], a[8], a[9], a[10], a[11]])
            guard p.count == 4 else { return nil }
            return ([n[0], n[1], p[0], p[1]], [n[2], n[3], p[2], p[3]])
        }
    }

    /// Window A: both windows in one launch each, B's kept. Window B: B's
    /// kept outputs, only for the very arrays A was paired with. nil: the
    /// window's own launches.
    static func paired(_ pair: Pair?, _ x: [MLXArray]) -> [MLXArray]? {
        guard let pair, let slot = pairSlot, x.count == 12 else { return nil }
        if let first = slot.first, let second = slot.second {
            guard x[0] === slot.hyper, x[1] === slot.branch, x[2] === slot.inject,
                (3 ..< 12).allSatisfy({ x[$0] === first[$0] })
            else { return nil }
            slot.second = nil
            return second
        }
        guard !slot.spent, x[0] !== slot.hyper else { return nil }
        slot.spent = true
        let b = [slot.hyper, slot.branch, slot.inject] + Array(x[3...])
        for j in 0 ..< 3 {
            guard b[j].shape == x[j].shape, b[j].dtype == x[j].dtype else { return nil }
        }
        guard let out = pair(x, b) else { return nil }
        slot.first = x
        slot.firstOut = out.0
        slot.second = out.1
        return out.0
    }

    /// The width-4 quad up-mix inputs `[combined, w, scales, biases, normed,
    /// act]`. Window A (its combined, normed and act are the pair launch's A
    /// outputs, and B's are still kept): both windows' up-mix in one launch,
    /// B's kept. Window B: B's kept up-mix, only for the very arrays it was
    /// computed from. nil: the window's own quad launch.
    static func pairedUpmix(_ x: [MLXArray]) -> [MLXArray]? {
        guard let slot = pairSlot, x.count == 6 else { return nil }
        if let up = slot.up {
            guard (0 ..< 6).allSatisfy({ x[$0] === up.inputs[$0] }) else { return nil }
            slot.up = nil
            return up.out
        }
        guard !slot.upSpent, let a = slot.firstOut, let b = slot.second, a.count == 4,
            b.count == 4, x[0] === a[2], x[4] === a[1], x[5] === a[3],
            let plan = Qwen4ExpHCFused.pairUpmixPlan()
        else { return nil }
        slot.upSpent = true
        let shapes = [[1, 4, 260], [1, 4, 8192], [1, 4, 256]]
        for (j, k) in [0, 4, 5].enumerated() {
            guard x[k].shape == shapes[j], x[k].dtype == .bfloat16 else { return nil }
        }
        let out: [MLXArray]
        if plan.factors {
            let f = cachedUpmixFactors(for: x[1], scales: x[2], biases: x[3])
            out = plan.launch([x[0], x[1], f, x[4], x[5], b[2], b[1], b[3]])
        } else {
            out = plan.launch(x + [b[2], b[1], b[3]])
        }
        guard out.count == 4 else { return nil }
        slot.up = ([b[2], x[1], x[2], x[3], b[1], b[3]], [out[2], out[3]])
        return [out[0], out[1]]
    }

    private static let pairNormKernel: MLXFast.MLXFastKernel? = windowPairNormSource.map {
        MLXFast.metalKernel(
            name: "qwen4_hc_norm_pair8",
            inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv", "hyper2", "branch2",
                "inject2"],
            outputNames: ["hidden", "normed", "hidden2", "normed2"], source: $0, header: "",
            ensureRowContiguous: true)
    }

    private static let pairProjectKernel = MLXFast.metalKernel(
        name: "qwen4_hc_window_projection_pair8",
        inputNames: ["x", "x2", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        outputNames: ["combined", "act", "combined2", "act2"],
        source: windowPairProjectionSource,
        header: qwen4HCActHeader + windowPairProjectionHeader,
        ensureRowContiguous: true)

    /// The pair launches beside the checked four-row `trial`, kept only where
    /// every output equals two `trial` launches bit for bit on each sample
    /// bank and the pair is faster (`preferAlternative`). Compile errors land
    /// in `error` and turn it off.
    static func choosePair(
        _ trial: Window, _ samples: [[MLXArray]], _ error: ErrorBox
    ) throws -> Pair? {
        guard pairEnabled, pairFixedEnabled, trial.tokens == 4, let normKernel = pairNormKernel,
            !samples.isEmpty
        else { return nil }
        let x = [1, 4, 8192]
        let pair = Pair(
            norm: normKernel.prepare(
                template: [("T", DType.bfloat16), ("WT", trial.weightType), ("H", 2048),
                    ("RESIDUAL", true)],
                grid: (512, 4, 8), threadGroup: (512, 1, 1),
                outputShapes: [x, x, x, x], outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16]),
            project: pairProjectKernel.prepare(
                template: [("T", DType.bfloat16), ("HOIST", Qwen4ExpHCWindowHoist.enabled)],
                grid: (256, 132, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1, 4, 260], [1, 4, 256], [1, 4, 260], [1, 4, 256]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16]))
        try error.check()
        var inputs = [([MLXArray], [MLXArray])]()
        for (i, a) in samples.enumerated() {
            guard a.count == 12 else { return nil }
            let seed = UInt64(9700 + i * 4)
            func sample(_ n: Int, _ offset: UInt64) -> MLXArray {
                MLXRandom.normal([1, 4, n], key: MLXRandom.key(seed + offset)).asType(.bfloat16)
            }
            let b = [sample(8192, 0), sample(2048, 1), (sigmoid(sample(4, 2)) * 2).asType(.bfloat16)]
                + Array(a[3...])
            try error.check()
            let ref = trial(a) + trial(b)
            guard ref.count == 8, let out = pair(a, b) else { return nil }
            let got = out.0 + out.1
            try error.check()
            guard got.count == 8 else { return nil }
            try checkedEval(ref, got)
            for j in 0 ..< 8 {
                guard ref[j].shape == got[j].shape, ref[j].dtype == .bfloat16,
                    got[j].dtype == .bfloat16
                else { return nil }
                let same = arrayEqual(ref[j].view(dtype: .uint16), got[j].view(dtype: .uint16))
                try error.check()
                try checkedEval(same)
                guard same.item(Bool.self) else { return nil }
            }
            inputs.append((a, b))
        }
        let faster = try Qwen4ExpKernelChoice.preferAlternative(
            "HC window pair rows=8", outputs: 8
        ) { alternative, i in
            let (a, b) = inputs[i % inputs.count]
            let result: [MLXArray]
            if alternative, let out = pair(a, b) {
                result = out.0 + out.1
            } else {
                result = trial(a) + trial(b)
            }
            try error.check()
            return result
        }
        try error.check()
        let forcePairChild = pairNormFastMode == .forceVec512 || pairNormFastMode == .forceSplit64
            || pairProjFactorsMode == .force
        return (faster || forcePairChild) ? qualifySums(pair, inputs) : nil
    }

    /// Kill: `DARKBLOOM_QWEN4_MTP_PAIR_HC_SUMS=0` keeps the pair projection
    /// adding each token's eight activations in every threadgroup.
    static let pairSumsEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_HC_SUMS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `DARKBLOOM_QWEN4_MTP_PAIR_HC_NORM_FAST=0|race|force|vec512|split64`.
    private enum PairNormFastMode { case off, race, forceVec512, forceSplit64 }
    private static let pairNormFastMode: PairNormFastMode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_HC_NORM_FAST"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "vec512" { return .forceVec512 }
        if raw == "force" || raw == "split64" { return .forceSplit64 }
        if ["0", "false", "no", "off"].contains(raw ?? "") { return .off }
        return .race
    }()

    /// `DARKBLOOM_QWEN4_MTP_PAIR_HC_PROJ_FACTORS=0|race|force`.
    private enum PairProjFactorsMode { case off, race, force }
    private static let pairProjFactorsMode: PairProjFactorsMode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_HC_PROJ_FACTORS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" { return .force }
        if ["0", "false", "no", "off"].contains(raw ?? "") { return .off }
        return .race
    }()

    private final class HCFactorCopy: @unchecked Sendable {
        weak var weight: MLXArray?
        let words: MLXArray
        init(weight: MLXArray, words: MLXArray) {
            self.weight = weight
            self.words = words
        }
    }
    private static let hcFactorLock = NSLock()
    nonisolated(unsafe) private static var projFactorWords = [ObjectIdentifier: HCFactorCopy]()
    nonisolated(unsafe) private static var upmixFactorWords = [ObjectIdentifier: HCFactorCopy]()

    static func interleaveFactors(_ scales: MLXArray, _ biases: MLXArray) -> MLXArray {
        let high = biases.view(dtype: .uint16).asType(.uint32) * MLXArray(UInt32(65_536))
        return contiguous(high + scales.view(dtype: .uint16).asType(.uint32))
    }

    static func cachedProjFactors(
        for weight: MLXArray, scales: MLXArray, biases: MLXArray
    ) -> MLXArray {
        let key = ObjectIdentifier(weight)
        if let found = hcFactorLock.withLock({ projFactorWords[key] }), found.weight === weight {
            return found.words
        }
        let words = interleaveFactors(scales, biases)
        return hcFactorLock.withLock {
            if let existing = projFactorWords[key], existing.weight === weight {
                return existing.words
            }
            projFactorWords[key] = HCFactorCopy(weight: weight, words: words)
            return words
        }
    }

    static func cachedUpmixFactors(
        for weight: MLXArray, scales: MLXArray, biases: MLXArray
    ) -> MLXArray {
        let key = ObjectIdentifier(weight)
        if let found = hcFactorLock.withLock({ upmixFactorWords[key] }), found.weight === weight {
            return found.words
        }
        let words = interleaveFactors(scales, biases)
        return hcFactorLock.withLock {
            if let existing = upmixFactorWords[key], existing.weight === weight {
                return existing.words
            }
            upmixFactorWords[key] = HCFactorCopy(weight: weight, words: words)
            return words
        }
    }

    static func clearUpmixFactorCache() {
        hcFactorLock.withLock { upmixFactorWords.removeAll() }
    }

    private static let pairNormSumsKernel: MLXFast.MLXFastKernel? = windowPairNormSumsSource.map {
        MLXFast.metalKernel(
            name: "qwen4_hc_norm_pair8_sums",
            inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv", "hyper2", "branch2",
                "inject2"],
            outputNames: ["hidden", "normed", "hidden2", "normed2", "lsums"], source: $0,
            header: "", ensureRowContiguous: true)
    }

    private static let pairNormFastHeader = """
using namespace metal;
template <typename W>
inline float4 hc_norm_load_w4(const device W* p) {
  return float4(static_cast<float>(p[0]), static_cast<float>(p[1]),
                static_cast<float>(p[2]), static_cast<float>(p[3]));
}
template <>
inline float4 hc_norm_load_w4<bfloat16_t>(const device bfloat16_t* p) {
  return float4(as_type<vec<bfloat16_t, 4>>(ushort4(*(const device packed_ushort4*)p)));
}
template <>
inline float4 hc_norm_load_w4<float>(const device float* p) {
  return float4(*(const device packed_float4*)p);
}

"""

    /// Vectorized `packed_ushort4` single-launch `pairNormSums` (`32 TGs x 512t`, `17/20 GPR`, `68 B` TGP, `0 B` spill).
    private static let pairNormSumsVec512Kernel = MLXFast.metalKernel(
        name: "qwen4_hc_norm_pair8_sums_vec512",
        inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv", "hyper2", "branch2", "inject2"],
        outputNames: ["hidden", "normed", "hidden2", "normed2", "lsums"],
        source: """
static_assert(alignof(packed_ushort4) == 2 && alignof(packed_float4) == 4, "packed align");
const uint lid = thread_position_in_threadgroup.x, stream = threadgroup_position_in_grid.y;
const uint tok8 = threadgroup_position_in_grid.z, tok = tok8 & 3u;
const bool second = tok8 >= 4u;
const uint simd_gid = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const auto hyper_p = second ? hyper2 : hyper, branch_p = second ? branch2 : branch, inject_p = second ? inject2 : inject;
device T* hidden_p = second ? hidden2 : hidden;
device T* normed_p = second ? normed2 : normed;
const T g = inject_p[tok * 4u + stream];
const uint off = lid * 4u;
const size_t h_off = (size_t(tok) * 4u + stream) * size_t(H) + off, b_off = size_t(tok) * size_t(H) + off;
const vec<T, 4> hv = as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(hyper_p + h_off)));
const vec<T, 4> bv = as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(branch_p + b_off)));
vec<T, 4> out_h; float xs[4]; float total = 0.0f;
_Pragma("clang loop unroll(full)")
for (int i = 0; i < 4; ++i) {
  const T weighted = bv[i] * g, h = hv[i] + weighted;
  out_h[i] = h;
  const float y = static_cast<float>(h), sq = y * y;
  xs[i] = y; total = sq + total;
}
*(device packed_ushort4*)(hidden_p + h_off) = as_type<ushort4>(out_h);
threadgroup float shared[16]; threadgroup float row_sum[1];
const float partial = simd_sum(total);
if (lane == 0u) shared[simd_gid] = partial;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float sum = simd_sum((lid < 16u) ? shared[lid] : 0.0f);
if (lid == 0u) row_sum[0] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float r = metal::precise::rsqrt(row_sum[0] * inv[0] + eps[0]);
const float4 wv = hc_norm_load_w4<WT>(weight + size_t(stream) * size_t(H) + off);
vec<T, 4> out_n; float rounded[4];
_Pragma("clang loop unroll(full)")
for (int i = 0; i < 4; ++i) {
  const T stored = static_cast<T>((xs[i] * r) * (1.0f + wv[i]));
  out_n[i] = stored; rounded[i] = static_cast<float>(stored);
}
*(device packed_ushort4*)(normed_p + h_off) = as_type<ushort4>(out_n);
float s = 0.0f; for (int i = 0; i < 4; ++i) s += rounded[i];
const float left = simd_shuffle_xor(s, ushort(1));
if ((lid & 1u) != 0u) {
  float tot = left; for (int i = 0; i < 4; ++i) tot += rounded[i];
  lsums[tok8 * (4u * uint(H) / 8u) + (stream * uint(H) + off) / 8u] = tot;
}
""",
        header: pairNormFastHeader, ensureRowContiguous: true)

    /// 64-TG (`256` threads/TG, saturates all 40 M5 Max cores!) Pass 1 (`17 GPR`, `0 B` TGP, `0 B` spill).
    private static let pairNormSums64P1Kernel = MLXFast.metalKernel(
        name: "qwen4_hc_norm_pair8_64tg_p1",
        inputNames: ["hyper", "branch", "inject", "hyper2", "branch2", "inject2"],
        outputNames: ["hidden", "hidden2", "sg_partials"],
        source: """
static_assert(alignof(packed_ushort4) == 2, "packed align");
const uint lid = thread_position_in_threadgroup.x;
const uint half_id = threadgroup_position_in_grid.y & 1u, stream = threadgroup_position_in_grid.y >> 1u;
const uint tok8 = threadgroup_position_in_grid.z, tok = tok8 & 3u;
const bool second = tok8 >= 4u;
const uint simd_gid = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const auto hyper_p = second ? hyper2 : hyper, branch_p = second ? branch2 : branch, inject_p = second ? inject2 : inject;
const auto hidden_p = second ? hidden2 : hidden;
const T g = inject_p[tok * 4u + stream];
const uint off = (half_id * 256u + lid) * 4u;
const size_t h_off = (size_t(tok) * 4u + stream) * size_t(H) + off, b_off = size_t(tok) * size_t(H) + off;
const vec<T, 4> hv = as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(hyper_p + h_off)));
const vec<T, 4> bv = as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(branch_p + b_off)));
vec<T, 4> out_h; float total = 0.0f;
_Pragma("clang loop unroll(full)")
for (int i = 0; i < 4; ++i) {
  const T weighted = bv[i] * g, h = hv[i] + weighted;
  out_h[i] = h;
  const float y = static_cast<float>(h), sq = y * y;
  total = sq + total;
}
*(device packed_ushort4*)(hidden_p + h_off) = as_type<ushort4>(out_h);
const float partial = simd_sum(total);
if (lane == 0u) sg_partials[(tok8 * 4u + stream) * 16u + half_id * 8u + simd_gid] = partial;
""",
        header: "using namespace metal;\n", ensureRowContiguous: true)

    /// 64-TG (`256` threads/TG, ZERO TG barriers!) Pass 2 (`18 GPR`, `0 B` TGP, `0 B` spill).
    private static let pairNormSums64P2Kernel = MLXFast.metalKernel(
        name: "qwen4_hc_norm_pair8_64tg_p2",
        inputNames: ["hidden", "hidden2", "weight", "eps", "inv", "sg_partials"],
        outputNames: ["normed", "normed2", "lsums"],
        source: """
static_assert(alignof(packed_ushort4) == 2 && alignof(packed_float4) == 4, "packed align");
const uint lid = thread_position_in_threadgroup.x;
const uint half_id = threadgroup_position_in_grid.y & 1u, stream = threadgroup_position_in_grid.y >> 1u;
const uint tok8 = threadgroup_position_in_grid.z, tok = tok8 & 3u;
const bool second = tok8 >= 4u;
const uint lane = thread_index_in_simdgroup;
const device T* hidden_p = second ? hidden2 : hidden;
device T* normed_p = second ? normed2 : normed;
const uint pbase = (tok8 * 4u + stream) * 16u;
const float row_sum = simd_sum(lane < 16u ? sg_partials[pbase + lane] : 0.0f);
const float r = metal::precise::rsqrt(row_sum * inv[0] + eps[0]);
const uint off = (half_id * 256u + lid) * 4u;
const size_t h_off = (size_t(tok) * 4u + stream) * size_t(H) + off;
const vec<T, 4> hv = as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)(hidden_p + h_off)));
const float4 wv = hc_norm_load_w4<WT>(weight + size_t(stream) * size_t(H) + off);
vec<T, 4> out_n; float rounded[4];
_Pragma("clang loop unroll(full)")
for (int i = 0; i < 4; ++i) {
  const T stored = static_cast<T>((static_cast<float>(hv[i]) * r) * (1.0f + wv[i]));
  out_n[i] = stored; rounded[i] = static_cast<float>(stored);
}
*(device packed_ushort4*)(normed_p + h_off) = as_type<ushort4>(out_n);
float s = 0.0f; for (int i = 0; i < 4; ++i) s += rounded[i];
const float left = simd_shuffle_xor(s, ushort(1));
if ((lid & 1u) != 0u) {
  float tot = left; for (int i = 0; i < 4; ++i) tot += rounded[i];
  lsums[tok8 * (4u * uint(H) / 8u) + (stream * uint(H) + off) / 8u] = tot;
}
""",
        header: pairNormFastHeader, ensureRowContiguous: true)

    /// Interleaved uint32 factors + double-buffered prefetch (`51 GPR` vs `110 GPR`, `16 KiB` TGP, `0 B` spill).
    private static let pairProjectSumsFactorsHeader = """
using namespace metal;
template <typename T, int N, int R, int NSG, int PB>
inline void hc_window_project_sums_factors(
    const device T* x, const device T* x2, const device float* xs,
    const device uint* w, const device uint* factors,
    device T* combined, device T* combined2, device T* act, device T* act2,
    threadgroup float* partial, uint row0, uint sg, uint lane, bool wide) {
  constexpr int blocks = 8192 / (32 * N), PBLOCKS = PB, PASSES = blocks / PBLOCKS;
  constexpr int STEP = PBLOCKS / NSG, OUTS = 8 * R, OWN = OUTS / NSG;
  static_assert(STEP >= 1 && OWN >= 1 && PASSES * PBLOCKS == blocks && OWN * NSG == OUTS && OUTS * PBLOCKS <= 128, "HC geom");
  static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2, "packed align");
  float acc[OWN];
  _Pragma("clang loop unroll(full)")
  for (int o = 0; o < OWN; ++o) acc[o] = 0.0f;
  #pragma clang loop unroll(disable)
  for (int p = 0; p < PASSES; ++p) {
    if (p > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 next_w[R]; uint next_f[R];
    {
      const uint col0 = ((uint(p * PBLOCKS) + sg * uint(STEP)) * 32u + lane) * uint(N);
      _Pragma("clang loop unroll(full)")
      for (int r = 0; r < R; ++r) {
        const uint pos = (row0 + uint(r)) * 8192u + col0;
        if (N == 8) next_w[r] = uint2(*(const device packed_uint2*)(w + (pos >> 2u)));
        else next_w[r].x = w[pos >> 2u];
        next_f[r] = factors[pos >> 6u];
      }
    }
    #pragma clang loop unroll(disable)
    for (int u = 0; u < STEP; ++u) {
      const uint local_b = sg * uint(STEP) + uint(u);
      const uint col = ((uint(p * PBLOCKS) + local_b) * 32u + lane) * uint(N);
      uchar4 q[R][N / 4]; float s[R], bias[R];
      _Pragma("clang loop unroll(full)")
      for (int r = 0; r < R; ++r) {
        q[r][0] = as_type<uchar4>(next_w[r].x);
        if (N == 8) q[r][N / 4 - 1] = as_type<uchar4>(next_w[r].y);
        s[r] = float(as_type<T>(ushort(next_f[r] & 0xffffu)));
        bias[r] = float(as_type<T>(ushort(next_f[r] >> 16u)));
      }
      if (u + 1 < STEP) {
        const uint ncol = col + 32u * uint(N);
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R; ++r) {
          const uint pos = (row0 + uint(r)) * 8192u + ncol;
          if (N == 8) next_w[r] = uint2(*(const device packed_uint2*)(w + (pos >> 2u)));
          else next_w[r].x = w[pos >> 2u];
          next_f[r] = factors[pos >> 6u];
        }
      }
      _Pragma("clang loop unroll(full)")
      for (int t = 0; t < 8; ++t) {
        const device T* xt = (t < 4 ? x : x2) + uint(t & 3) * 8192u;
        float4 xv[N / 4]; float sum = 0.0f;
        if (N == 8) {
          if (wide) {
            const uint4 q4 = *(const device uint4*)(xt + col);
            xv[0] = float4(as_type<vec<T, 4>>(q4.xy));
            xv[N / 4 - 1] = float4(as_type<vec<T, 4>>(q4.zw));
          } else {
            const device packed_ushort4* a = (const device packed_ushort4*)(xt + col);
            xv[0] = float4(as_type<vec<T, 4>>(ushort4(a[0])));
            xv[N / 4 - 1] = float4(as_type<vec<T, 4>>(ushort4(a[N / 4 - 1])));
          }
          sum = xs[uint(t) * 1024u + (col >> 3u)];
        } else {
          const device packed_ushort4* a = (const device packed_ushort4*)(xt + col);
          xv[0] = float4(as_type<vec<T, 4>>(ushort4(a[0])));
          for (int k = 0; k < 4; ++k) sum += xv[0][k];
        }
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R; ++r) {
          float dot = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < N / 4; ++j)
            for (int k = 0; k < 4; ++k) dot += xv[j][k] * q[r][j][k];
          partial[(uint(t * R + r) * uint(PBLOCKS) + local_b) * 32u + lane] = s[r] * dot + sum * bias[r];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("clang loop unroll(full)")
    for (int o = 0; o < OWN; ++o) {
      const uint out_idx = uint(o * NSG) + sg;
      _Pragma("clang loop unroll(full)")
      for (int i = 0; i < PBLOCKS; ++i)
        acc[o] += partial[(out_idx * uint(PBLOCKS) + uint(i)) * 32u + lane];
    }
  }
  _Pragma("clang loop unroll(full)")
  for (int o = 0; o < OWN; ++o) {
    const float reduced = simd_sum(acc[o]);
    if (lane == 0u) {
      const uint out_idx = uint(o * NSG) + sg, token = out_idx / uint(R), row = row0 + out_idx % uint(R);
      const T value = T(reduced);
      device T* c = token < 4u ? combined : combined2;
      device T* act_p = token < 4u ? act : act2;
      const uint tk = token & 3u;
      c[tk * 260u + (N == 8 ? 0u : 256u) + row] = value;
      if (N == 8) act_p[tk * 256u + row] = hca_activate(value);
    }
  }
}

"""

    private static let pairProjectSumsFactorsKernel = MLXFast.metalKernel(
        name: "qwen4_hc_window_projection_pair8_sums_factors",
        inputNames: ["x", "x2", "xs", "down_w", "down_f", "inject_w", "inject_f"],
        outputNames: ["combined", "act", "combined2", "act2"],
        source: """
const uint tg = threadgroup_position_in_grid.y, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
threadgroup float partial[16 * 8 * 32];
if (tg < 4u) {
  hc_window_project_sums_factors<T, 4, 1, 4, 16>(x, x2, xs, inject_w, inject_f,
      combined, combined2, act, act2, partial, tg, sg, lane, false);
} else {
  const bool wide = ((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(x2)) & 15ul) == 0ul;
  hc_window_project_sums_factors<T, 8, 2, 4, 8>(x, x2, xs, down_w, down_f,
      combined, combined2, act, act2, partial, 2u * (tg - 4u), sg, lane, wide);
}
""",
        header: qwen4HCActHeader + "\n" + pairProjectSumsFactorsHeader,
        ensureRowContiguous: true)

    private static let pairProjectSumsKernel = MLXFast.metalKernel(
        name: "qwen4_hc_window_projection_pair8_sums",
        inputNames: [
            "x", "x2", "xs", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b",
        ],
        outputNames: ["combined", "act", "combined2", "act2"],
        source: windowPairSumsProjectionSource,
        header: qwen4HCActHeader + windowPairProjectionHeader + windowPairSumsProjectionHeader,
        ensureRowContiguous: true)

    /// `pair` with the sums launches where all eight outputs equal `pair`'s
    /// bit for bit on every sample at three input scales; else `pair`.
    /// Also qualifies & cold-races 40-core/vectorized `pairNormSums` and
    /// interleaved-factor `pairProjectSums` (`51 GPR`, `176 MB >> 48 MB` SLC).
    private static func qualifySums(_ pair: Pair, _ inputs: [([MLXArray], [MLXArray])]) -> Pair {
        hcFactorLock.withLock { projFactorWords.removeAll() }
        guard pairSumsEnabled, let normKernel = pairNormSumsKernel, !inputs.isEmpty,
            let first = inputs.first?.0, first.count == 12
        else { return pair }
        let x = [1, 4, 8192]
        let wt = first[3].dtype
        let qualified = try? withError { fault -> Pair? in
            var candidate = pair
            let baseNorm = normKernel.prepare(
                template: [("T", DType.bfloat16), ("WT", wt), ("H", 2048), ("RESIDUAL", true)],
                grid: (512, 4, 8), threadGroup: (512, 1, 1),
                outputShapes: [x, x, x, x, [8 * 1024]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16, .float32])
            let baseProj = pairProjectSumsKernel.prepare(
                template: [("T", DType.bfloat16), ("HOIST", Qwen4ExpHCWindowHoist.enabled)],
                grid: (128, 132, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, 4, 260], [1, 4, 256], [1, 4, 260], [1, 4, 256]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
            candidate.sums = (norm: baseNorm, normP2: nil, project: baseProj, projectFactors: nil)
            try fault.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (a, b) in inputs {
                for scale in [Float(1), 30, 0.01] {
                    func scaled(_ v: [MLXArray]) -> [MLXArray] {
                        [(v[0] * scale).asType(.bfloat16), (v[1] * scale).asType(.bfloat16)]
                            + Array(v[2...])
                    }
                    let (sa, sb) = scale == 1 ? (a, b) : (scaled(a), scaled(b))
                    guard let want = pair(sa, sb), let got = candidate(sa, sb) else { return nil }
                    let ref = want.0 + want.1
                    let out = got.0 + got.1
                    try fault.check()
                    guard ref.count == 8, out.count == 8 else { return nil }
                    var same: [MLXArray] = []
                    for (r, o) in zip(ref, out) {
                        if r.shape == o.shape && r.dtype == o.dtype {
                            same.append(arrayEqual(r.view(dtype: .uint16), o.view(dtype: .uint16)))
                        } else {
                            same.append(MLXArray(false))
                        }
                    }
                    try checkedEval(same)
                    try fault.check()
                    guard same.allSatisfy({ $0.item(Bool.self) }) else { return nil }
                }
            }

            // (C)(i) Vectorized 512t (32 TGs, 15 GPR) & 64-TG 40-core saturation (256t, 0 B TGP)
            if pairNormFastMode != .off {
                var normNote = "off"
                let pickedNorm = (try? withError { nf -> (MLXFast.MLXFastKernel.Launch, MLXFast.MLXFastKernel.Launch?)? in
                    let vec512 = pairNormSumsVec512Kernel.prepare(
                        template: [("T", DType.bfloat16), ("WT", wt), ("H", 2048)],
                        grid: (512, 4, 8), threadGroup: (512, 1, 1),
                        outputShapes: [x, x, x, x, [8 * 1024]],
                        outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16, .float32])
                    let p1 = pairNormSums64P1Kernel.prepare(
                        template: [("T", DType.bfloat16), ("H", 2048)],
                        grid: (256, 8, 8), threadGroup: (256, 1, 1),
                        outputShapes: [x, x, [32 * 16]],
                        outputDTypes: [.bfloat16, .bfloat16, .float32])
                    let p2 = pairNormSums64P2Kernel.prepare(
                        template: [("T", DType.bfloat16), ("WT", wt), ("H", 2048)],
                        grid: (256, 8, 8), threadGroup: (256, 1, 1),
                        outputShapes: [x, x, [8 * 1024]],
                        outputDTypes: [.bfloat16, .bfloat16, .float32])
                    try nf.check()

                    func checkNorm(_ got: [MLXArray], _ want: [MLXArray]) throws -> Bool {
                        guard got.count == 5, want.count == 5 else { return false }
                        var checks: [MLXArray] = []
                        for j in 0 ..< 5 {
                            let bits: DType = want[j].dtype.size == 2 ? .uint16 : .uint32
                            checks.append(
                                arrayEqual(got[j].view(dtype: bits), want[j].view(dtype: bits)))
                        }
                        try checkedEval(checks)
                        try nf.check()
                        return checks.allSatisfy { $0.item(Bool.self) }
                    }

                    var okVec = true
                    var ok64 = true
                    for (a, b) in inputs {
                        for scale in [Float(1), 30, 0.01] {
                            let hA = scale == 1 ? a[0] : (a[0] * scale).asType(.bfloat16)
                            let bA = scale == 1 ? a[1] : (a[1] * scale).asType(.bfloat16)
                            let hB = scale == 1 ? b[0] : (b[0] * scale).asType(.bfloat16)
                            let bB = scale == 1 ? b[1] : (b[1] * scale).asType(.bfloat16)
                            let want = baseNorm([hA, bA, a[2], a[3], a[4], a[5], hB, bB, b[2]])
                            try nf.check()
                            if okVec {
                                let g = vec512([hA, bA, a[2], a[3], a[4], a[5], hB, bB, b[2]])
                                try nf.check()
                                if !(try checkNorm(g, want)) { okVec = false }
                            }
                            if ok64 {
                                let r1 = p1([hA, bA, a[2], hB, bB, b[2]])
                                try nf.check()
                                if r1.count == 3 {
                                    let r2 = p2([r1[0], r1[1], a[3], a[4], a[5], r1[2]])
                                    try nf.check()
                                    if r2.count == 3 {
                                        let g = [r1[0], r2[0], r1[1], r2[1], r2[2]]
                                        if !(try checkNorm(g, want)) { ok64 = false }
                                    } else { ok64 = false }
                                } else { ok64 = false }
                            }
                        }
                    }
                    guard okVec || ok64 else { normNote = "mismatch"; return nil }
                    switch pairNormFastMode {
                    case .off: return nil
                    case .forceVec512:
                        guard okVec else { normNote = "vec512 mismatch"; return nil }
                        normNote = "bit-exact, forced=vec512"
                        return (vec512, nil)
                    case .forceSplit64:
                        guard ok64 else { normNote = "split64 mismatch"; return nil }
                        normNote = "bit-exact, forced=split64"
                        return (p1, p2)
                    case .race:
                        // 80-block ring = full 40-layer decode cycle working set.
                        let ringCount = 80
                        var rHA: [MLXArray] = []
                        var rBA: [MLXArray] = []
                        var rIA: [MLXArray] = []
                        var rHB: [MLXArray] = []
                        var rBB: [MLXArray] = []
                        var rIB: [MLXArray] = []
                        var rW: [MLXArray] = []
                        let zeroW = MLXArray(Float(0)).asType(wt)
                        try checkedEval(zeroW)
                        for idx in 0 ..< ringCount {
                            let src = inputs[idx % inputs.count]
                            let sc: Float = idx % 2 == 0 ? 1.0 : 3.0
                            let s0 = UInt64(9750 + idx * 6)
                            let h0 = (MLXRandom.normal([1, 4, 8192], key: MLXRandom.key(s0)) * sc).asType(.bfloat16)
                            let b0 = (MLXRandom.normal([1, 4, 2048], key: MLXRandom.key(s0 + 1)) * sc).asType(.bfloat16)
                            let i0 = (sigmoid(MLXRandom.normal([1, 4, 4], key: MLXRandom.key(s0 + 2))) * 2).asType(.bfloat16)
                            let h1 = (MLXRandom.normal([1, 4, 8192], key: MLXRandom.key(s0 + 3)) * sc).asType(.bfloat16)
                            let b1 = (MLXRandom.normal([1, 4, 2048], key: MLXRandom.key(s0 + 4)) * sc).asType(.bfloat16)
                            let i1 = (sigmoid(MLXRandom.normal([1, 4, 4], key: MLXRandom.key(s0 + 5))) * 2).asType(.bfloat16)
                            let wc = src.0[3] + zeroW
                            try checkedEval(h0, b0, i0, h1, b1, i1, wc)
                            rHA.append(h0); rBA.append(b0); rIA.append(i0)
                            rHB.append(h1); rBB.append(b1); rIB.append(i1)
                            rW.append(wc)
                        }
                        let epsA = first[4]
                        let invA = first[5]
                        func runNormRing(_ mode: Int) -> [MLXArray] {
                            var outs: [MLXArray] = []
                            outs.reserveCapacity(ringCount * 5)
                            for idx in 0 ..< ringCount {
                                if mode == 1 {
                                    outs.append(contentsOf: vec512([rHA[idx], rBA[idx], rIA[idx], rW[idx], epsA, invA, rHB[idx], rBB[idx], rIB[idx]]))
                                } else if mode == 2 {
                                    let q1 = p1([rHA[idx], rBA[idx], rIA[idx], rHB[idx], rBB[idx], rIB[idx]])
                                    if q1.count == 3 {
                                        let q2 = p2([q1[0], q1[1], rW[idx], epsA, invA, q1[2]])
                                        outs.append(contentsOf: q2)
                                    }
                                } else {
                                    outs.append(contentsOf: baseNorm([rHA[idx], rBA[idx], rIA[idx], rW[idx], epsA, invA, rHB[idx], rBB[idx], rIB[idx]]))
                                }
                            }
                            return outs
                        }
                        var best = 0
                        var stats: [String] = []
                        if okVec {
                            let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 12, warmup: 2, cutoff: 0.985) { alt in
                                runNormRing(alt ? 1 : best)
                            }
                            stats.append(String(format: "vec512=%.4f", r.ratio))
                            if r.won { best = 1 }
                        }
                        if ok64 {
                            let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 12, warmup: 2, cutoff: 0.985) { alt in
                                runNormRing(alt ? 2 : best)
                            }
                            stats.append(String(format: "split64=%.4f", r.ratio))
                            if r.won { best = 2 }
                        }
                        try nf.check()
                        let lbl = best == 1 ? "selected vec512" : (best == 2 ? "selected split64" : "kept base")
                        normNote = "bit-exact, \(lbl) (cold80: \(stats.joined(separator: ", ")))"
                        if best == 1 { return (vec512, nil) }
                        if best == 2 { return (p1, p2) }
                        return nil
                    }
                }) ?? nil
                if let pickedNorm, var s = candidate.sums {
                    s.norm = pickedNorm.0
                    s.normP2 = pickedNorm.1
                    candidate.sums = s
                }
                FileHandle.standardError.write(
                    Data("[qwen4-hc-pair-norm-fast] \(normNote)\n".utf8))
            }

            // (C)(ii) Interleaved uint32 factors + prefetch for pairProjectSums (51 GPR vs 110 GPR!)
            if pairProjFactorsMode != .off {
                var projNote = "off"
                let pickedProj = (try? withError { pf -> MLXFast.MLXFastKernel.Launch? in
                    let projF = pairProjectSumsFactorsKernel.prepare(
                        template: [("T", DType.bfloat16)],
                        grid: (128, 132, 1), threadGroup: (128, 1, 1),
                        outputShapes: [[1, 4, 260], [1, 4, 256], [1, 4, 260], [1, 4, 256]],
                        outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
                    try pf.check()
                    var okProj = true
                    for (a, b) in inputs {
                        let dF = interleaveFactors(a[7], a[8])
                        let iF = interleaveFactors(a[10], a[11])
                        try checkedEval(dF, iF)
                        for scale in [Float(1), 30, 0.01] {
                            let hA = scale == 1 ? a[0] : (a[0] * scale).asType(.bfloat16)
                            let bA = scale == 1 ? a[1] : (a[1] * scale).asType(.bfloat16)
                            let hB = scale == 1 ? b[0] : (b[0] * scale).asType(.bfloat16)
                            let bB = scale == 1 ? b[1] : (b[1] * scale).asType(.bfloat16)
                            let nOut = baseNorm([hA, bA, a[2], a[3], a[4], a[5], hB, bB, b[2]])
                            guard nOut.count == 5 else { return nil }
                            let want = baseProj([nOut[1], nOut[3], nOut[4], a[6], a[7], a[8], a[9], a[10], a[11]])
                            let got = projF([nOut[1], nOut[3], nOut[4], a[6], dF, a[9], iF])
                            try pf.check()
                            guard want.count == 4, got.count == 4 else { okProj = false; break }
                            var checks: [MLXArray] = []
                            for j in 0 ..< 4 {
                                checks.append(arrayEqual(got[j].view(dtype: .uint16), want[j].view(dtype: .uint16)))
                            }
                            try checkedEval(checks)
                            try pf.check()
                            if !checks.allSatisfy({ $0.item(Bool.self) }) { okProj = false; break }
                        }
                        if !okProj { break }
                    }
                    guard okProj else { projNote = "mismatch"; return nil }
                    if pairProjFactorsMode == .force {
                        projNote = "bit-exact, forced"
                        return projF
                    }
                    // 80 cloned HC proj blocks = 176 MB >> 48 MB M5 Max SLC.
                    let ringCount = 80
                    let zeroU = MLXArray(UInt32(0))
                    let zeroB = MLXArray(Float(0)).asType(.bfloat16)
                    try checkedEval(zeroU, zeroB)
                    var rX0: [MLXArray] = []
                    var rX1: [MLXArray] = []
                    var rXS: [MLXArray] = []
                    var rDW: [MLXArray] = []
                    var rDS: [MLXArray] = []
                    var rDB: [MLXArray] = []
                    var rDF: [MLXArray] = []
                    var rIW: [MLXArray] = []
                    var rIS: [MLXArray] = []
                    var rIB: [MLXArray] = []
                    var rIF: [MLXArray] = []
                    for idx in 0 ..< ringCount {
                        let src = inputs[idx % inputs.count].0
                        let (dw, ds, db) = try Qwen4ExpHCPrefillNax.cloneBank(
                            src[6], src[7], src[8], zeroU: zeroU, zeroB: zeroB)
                        let (iw, isc, ib) = try Qwen4ExpHCPrefillNax.cloneBank(
                            src[9], src[10], src[11], zeroU: zeroU, zeroB: zeroB)
                        let df = interleaveFactors(ds, db)
                        let ifc = interleaveFactors(isc, ib)
                        let sc: Float = idx % 2 == 0 ? 1.0 : 3.0
                        let s0 = UInt64(9800 + idx * 3)
                        let x0 = (MLXRandom.normal([1, 4, 8192], key: MLXRandom.key(s0)) * sc).asType(.bfloat16)
                        let x1 = (MLXRandom.normal([1, 4, 8192], key: MLXRandom.key(s0 + 1)) * sc).asType(.bfloat16)
                        let xs = (MLXRandom.normal([8 * 1024], key: MLXRandom.key(s0 + 2)) * sc).asType(.float32)
                        try checkedEval(df, ifc, x0, x1, xs)
                        rX0.append(x0); rX1.append(x1); rXS.append(xs)
                        rDW.append(dw); rDS.append(ds); rDB.append(db); rDF.append(df)
                        rIW.append(iw); rIS.append(isc); rIB.append(ib); rIF.append(ifc)
                    }
                    let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 12, warmup: 2, cutoff: 0.985) { alt in
                        var outs: [MLXArray] = []
                        outs.reserveCapacity(ringCount * 4)
                        for idx in 0 ..< ringCount {
                            if alt {
                                outs.append(contentsOf: projF([rX0[idx], rX1[idx], rXS[idx], rDW[idx], rDF[idx], rIW[idx], rIF[idx]]))
                            } else {
                                outs.append(contentsOf: baseProj([rX0[idx], rX1[idx], rXS[idx], rDW[idx], rDS[idx], rDB[idx], rIW[idx], rIS[idx], rIB[idx]]))
                            }
                        }
                        return outs
                    }
                    try pf.check()
                    projNote = String(
                        format: "bit-exact, %@ (cold80: factors=%.4f)",
                        r.won ? "selected" : "kept base", r.ratio)
                    return r.won ? projF : nil
                }) ?? nil
                if let pickedProj, var s = candidate.sums {
                    s.projectFactors = pickedProj
                    candidate.sums = s
                } else {
                    hcFactorLock.withLock { projFactorWords.removeAll() }
                }
                FileHandle.standardError.write(
                    Data("[qwen4-hc-pair-proj-factors] \(projNote)\n".utf8))
            }

            return candidate
        }
        let chosen = qualified ?? nil
        if chosen == nil { hcFactorLock.withLock { projFactorWords.removeAll() } }
        FileHandle.standardError.write(
            Data("[qwen4-hc-pair] window pair sums \(chosen != nil ? "bit-exact, used" : "off")\n".utf8))
        return chosen ?? pair
    }
}

// Both copied windows' up-mix in one launch with true 8-row weight reuse:
// 513 threadgroups (half the old 1026-TG grid), loading `lo[4], hi[4],
// scale[4], bias[4]` (2.23 MB) ONCE per column SIMD group, then computing
// Window A (t=0..3) and Window B (t=4..7) in two rolled passes sharing `v[16]`
// via `qwen4_lane_sum<16>` (0 B TGP, 0 B spill, identical per-element order).
extension Qwen4ExpHCFused {
    /// Kill: `DARKBLOOM_QWEN4_MTP_PAIR_HC_UPMIX=0`.
    static let pairUpmixEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_HC_UPMIX"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `DARKBLOOM_QWEN4_MTP_PAIR_HC_UPMIX_FACTORS=0|race|force`.
    private enum PairUpmixFactorsMode { case off, race, force }
    private static let pairUpmixFactorsMode: PairUpmixFactorsMode = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_HC_UPMIX_FACTORS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" { return .force }
        if ["0", "false", "no", "off"].contains(raw ?? "") { return .off }
        return .race
    }()

    nonisolated(unsafe) private static var pairUpmix8:
        (launch: MLXFast.MLXFastKernel.Launch, factors: Bool)?

    static func pairUpmixLaunch() -> MLXFast.MLXFastKernel.Launch? {
        launchCacheLock.withLock { pairUpmix8?.launch }
    }

    static func pairUpmixPlan() -> (launch: MLXFast.MLXFastKernel.Launch, factors: Bool)? {
        launchCacheLock.withLock { pairUpmix8 }
    }

    private static let pairUpmixReduce: String = Qwen4ExpLaneSums.on("quad")
        ? "const T up = T(qwen4_lane_sum<16>(v, lane));"
        : """
          T up = T(0);
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < 16; ++i) {
              const T r = T(simd_sum(v[i]));
              up = lane == uint(i) ? r : up;
          }
          """

    private static let pairUpmixReuseSource = """
        const uint tg = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        if (tg == 512u) {
            if (sg == 0u) {
                const bool second = lane >= 16u;
                const uint l = second ? lane - 16u : lane;
                const device T* c_p = second ? combined2 : combined;
                device T* inj_p = second ? injection2 : injection;
                T raw = c_p[(l / 4u) * 260u + 256u + (l % 4u)];
                T scaled = raw / T(4.0f);
                T gate = hcu_sigmoid(scaled);
                inj_p[l] = T(2.0f) * gate;
            }
            return;
        }
        const uint column = tg * 4u + sg;
        const uint lt = (lane / 4u) % 4u;
        const uint ls = lane % 4u;
        uchar4 lo[4], hi[4];
        float scale[4], bias[4];
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 4; ++s) {
            const uint row = column + uint(s) * 2048u;
            const uint2 words = uint2(*(const device packed_uint2*)(w + row * 64u + lane * 2u));
            lo[s] = as_type<uchar4>(words.x);
            hi[s] = as_type<uchar4>(words.y);
            scale[s] = float(scales[row * 4u + lane / 8u]);
            bias[s] = float(biases[row * 4u + lane / 8u]);
        }
        T stream_a = T(0), stream_b = T(0);
        if (lane < 16u) {
            const uint soff = lt * 8192u + column + ls * 2048u;
            stream_a = normed[soff];
            stream_b = normed2[soff];
        }
        #pragma clang loop unroll(disable)
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const device T* act_p = half_idx == 0 ? act : act2;
            device T* mixed_p = half_idx == 0 ? mixed : mixed2;
            const T stream_v = half_idx == 0 ? stream_a : stream_b;
            float v[16];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < 4; ++t) {
                const device packed_ushort4* a =
                    (const device packed_ushort4*)(act_p + uint(t) * 256u + lane * 8u);
                const vec<T, 4> a0 = as_type<vec<T, 4>>(ushort4(a[0]));
                const vec<T, 4> a1 = as_type<vec<T, 4>>(ushort4(a[1]));
                float xv[8];
                float sum = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) { sum += a0[i]; xv[i] = a0[i]; }
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) { sum += a1[i]; xv[4 + i] = a1[i]; }
                _Pragma("clang loop unroll(full)")
                for (int s = 0; s < 4; ++s) {
                    float accum = 0.0f;
                    for (int i = 0; i < 4; ++i) accum += xv[i] * lo[s][i];
                    for (int i = 0; i < 4; ++i) accum += xv[4 + i] * hi[s][i];
                    v[t * 4 + s] = scale[s] * accum + sum * bias[s];
                }
            }
            \(pairUpmixReduce)
            const T gate = hcu_sigmoid(up);
            const T product = gate * stream_v;
            const T lifted = product + T(0);
            const float l1 = quad_broadcast(float(lifted), ushort(1));
            const float l2 = quad_broadcast(float(lifted), ushort(2));
            const float l3 = quad_broadcast(float(lifted), ushort(3));
            if (ls == 0u && lane < 16u) {
                T total = lifted;
                total = T(l1) + total;
                total = T(l2) + total;
                total = T(l3) + total;
                mixed_p[lt * 2048u + column] = total * T(0.25f);
            }
        }
        """

    private static let pairUpmixKernel = MLXFast.metalKernel(
        name: "qwen4_hc_upmix_act_quad_pair8_reuse",
        inputNames: ["combined", "w", "scales", "biases", "normed", "act", "combined2",
            "normed2", "act2"],
        outputNames: ["mixed", "injection", "mixed2", "injection2"],
        source: pairUpmixReuseSource,
        header: Qwen4ExpLaneSums.on("quad")
            ? upmixHeader + Qwen4ExpLaneSums.header : upmixHeader,
        ensureRowContiguous: true)

    /// Interleaved uint32 factors packed in `fp[4]` (`79 GPR <= 80, 0 B spill, 0 B TGP`),
    /// derived directly from `pairUpmixReuseSource` so every op stays 0-ULP bit-exact.
    private static let pairUpmixFactorsSource: String = pairUpmixReuseSource
        .replacingOccurrences(of: "float scale[4], bias[4];", with: "uint fp[4];")
        .replacingOccurrences(
            of: "scale[s] = float(scales[row * 4u + lane / 8u]);",
            with: "fp[s] = factors[row * 4u + (lane >> 3u)];")
        .replacingOccurrences(
            of: "bias[s] = float(biases[row * 4u + lane / 8u]);",
            with: "")
        .replacingOccurrences(
            of: "v[t * 4 + s] = scale[s] * accum + sum * bias[s];",
            with: "v[t * 4 + s] = float(as_type<T>(ushort(fp[s] & 0xffffu))) * accum + sum * float(as_type<T>(ushort(fp[s] >> 16u)));")

    private static let pairUpmixFactorsKernel = MLXFast.metalKernel(
        name: "qwen4_hc_upmix_act_quad_pair8_factors",
        inputNames: ["combined", "w", "factors", "normed", "act", "combined2", "normed2", "act2"],
        outputNames: ["mixed", "injection", "mixed2", "injection2"],
        source: pairUpmixFactorsSource,
        header: (Qwen4ExpLaneSums.on("quad")
            ? upmixHeader + "\n" + Qwen4ExpLaneSums.header : upmixHeader) + "\n",
        ensureRowContiguous: true)

    /// After `preCheckQuadUpmix`. The pair launch beside two width-4 quad
    /// launches on each real up bank (A and B: fresh inputs on the same
    /// bank), kept only if all four outputs match bit for bit on every bank
    /// and it is faster (`preferAlternative`). Also qualifies & cold-races
    /// interleaved-factor `pairUpmixFactors` across 80 cloned blocks (`178 MB >> SLC`).
    static func preCheckPairUpmix8(_ mixers: [Qwen4ExpGatedResidual]) {
        launchCacheLock.withLock { pairUpmix8 = nil }
        Qwen4ExpHCWindow.clearUpmixFactorCache()
        var chosen: (launch: MLXFast.MLXFastKernel.Launch, factors: Bool)? = nil
        defer {
            FileHandle.standardError.write(
                Data("[qwen4-hc-pair] upmix pair8 \(chosen != nil ? "on" : "off")\n".utf8))
        }
        guard Qwen4ExpHCWindow.pairEnabled, Qwen4ExpHCWindow.pairFixedEnabled, pairUpmixEnabled,
            Device.defaultDevice().deviceType == .gpu, !mixers.isEmpty,
            let quad = quadUpmixLaunch(tokens: 4)
        else { return }
        let selected = try? withError { error -> (launch: MLXFast.MLXFastKernel.Launch, factors: Bool)? in
            let candidate = pairUpmixKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (32, 4 * 513, 1), threadGroup: (32, 4, 1),
                outputShapes: [[1, 4, 2048], [1, 4, 4], [1, 4, 2048], [1, 4, 4]],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
            try error.check()
            var samples = [([MLXArray], [MLXArray])]()
            for (i, mixer) in mixers.enumerated() {
                let seed = UInt64(9900 + 8 * i)
                func sample(_ n: Int, _ offset: UInt64) -> MLXArray {
                    MLXRandom.normal([1, 4, n], key: MLXRandom.key(seed + offset))
                        .asType(.bfloat16)
                }
                let normed = sample(8192, 0)
                try error.check()
                guard let plan = mixer.fusedPlan(normed), plan.hidden == 2048,
                    plan.hcCount == 4, plan.rows == 256, plan.packsPerThread == 2,
                    plan.up.bits == 8, plan.up.groupSize == 64, let biases = plan.up.biases
                else { return nil }
                let a = [sample(260, 1), plan.up.weight, plan.up.scales, biases, normed, sample(256, 2)]
                let b = [
                    sample(260, 3), plan.up.weight, plan.up.scales, biases, sample(8192, 4),
                    sample(256, 5),
                ]
                try error.check()
                samples.append((a, b))
            }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            for (a, b) in samples {
                let ref = quad(a) + quad(b)
                let got = candidate(a + [b[0], b[4], b[5]])
                try error.check()
                guard ref.count == 4, got.count == 4 else { return nil }
                try checkedEval(ref, got)
                for j in 0 ..< 4 {
                    guard ref[j].shape == got[j].shape, ref[j].dtype == .bfloat16,
                        got[j].dtype == .bfloat16
                    else { return nil }
                    let same = arrayEqual(ref[j].view(dtype: .uint16), got[j].view(dtype: .uint16))
                    try error.check()
                    try checkedEval(same)
                    guard same.item(Bool.self) else { return nil }
                }
            }
            try error.check()
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "HC upmix pair rows=8", outputs: 4
            ) { alternative, i in
                let (a, b) = samples[i % samples.count]
                let out = alternative ? candidate(a + [b[0], b[4], b[5]]) : quad(a) + quad(b)
                try error.check()
                return out
            }
            try error.check()
            guard faster || pairUpmixFactorsMode == .force else { return nil }
            var best: (launch: MLXFast.MLXFastKernel.Launch, factors: Bool) = (candidate, false)
            if pairUpmixFactorsMode != .off {
                var upNote = "off"
                let pickedF = (try? withError { uf -> MLXFast.MLXFastKernel.Launch? in
                    let candF = pairUpmixFactorsKernel.prepare(
                        template: [("T", DType.bfloat16)],
                        grid: (32, 4 * 513, 1), threadGroup: (32, 4, 1),
                        outputShapes: [[1, 4, 2048], [1, 4, 4], [1, 4, 2048], [1, 4, 4]],
                        outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16])
                    try uf.check()
                    var okF = true
                    for (a, b) in samples {
                        let fw = Qwen4ExpHCWindow.interleaveFactors(a[2], a[3])
                        try checkedEval(fw)
                        for scale in [Float(1), 30, 0.01] {
                            let c0 = scale == 1 ? a[0] : (a[0] * scale).asType(.bfloat16)
                            let n0 = scale == 1 ? a[4] : (a[4] * scale).asType(.bfloat16)
                            let t0 = scale == 1 ? a[5] : (a[5] * scale).asType(.bfloat16)
                            let c1 = scale == 1 ? b[0] : (b[0] * scale).asType(.bfloat16)
                            let n1 = scale == 1 ? b[4] : (b[4] * scale).asType(.bfloat16)
                            let t1 = scale == 1 ? b[5] : (b[5] * scale).asType(.bfloat16)
                            let want = candidate([c0, a[1], a[2], a[3], n0, t0, c1, n1, t1])
                            let got = candF([c0, a[1], fw, n0, t0, c1, n1, t1])
                            try uf.check()
                            guard want.count == 4, got.count == 4 else { okF = false; break }
                            var checks: [MLXArray] = []
                            for j in 0 ..< 4 {
                                checks.append(arrayEqual(got[j].view(dtype: .uint16), want[j].view(dtype: .uint16)))
                            }
                            try checkedEval(checks)
                            try uf.check()
                            if !checks.allSatisfy({ $0.item(Bool.self) }) { okF = false; break }
                        }
                        if !okF { break }
                    }
                    guard okF else { upNote = "mismatch"; return nil }
                    if pairUpmixFactorsMode == .force {
                        upNote = "bit-exact, forced"
                        return candF
                    }
                    // 80 cloned upmix banks = 178 MB >> 48 MB M5 Max SLC.
                    let ringCount = 80
                    let zeroU = MLXArray(UInt32(0))
                    let zeroB = MLXArray(Float(0)).asType(.bfloat16)
                    try checkedEval(zeroU, zeroB)
                    var rW: [MLXArray] = []
                    var rS: [MLXArray] = []
                    var rB: [MLXArray] = []
                    var rF: [MLXArray] = []
                    var rC0: [MLXArray] = []
                    var rN0: [MLXArray] = []
                    var rT0: [MLXArray] = []
                    var rC1: [MLXArray] = []
                    var rN1: [MLXArray] = []
                    var rT1: [MLXArray] = []
                    for idx in 0 ..< ringCount {
                        let (sa, sb) = samples[idx % samples.count]
                        let (wc, sc, bc) = try Qwen4ExpHCPrefillNax.cloneBank(
                            sa[1], sa[2], sa[3], zeroU: zeroU, zeroB: zeroB)
                        let fc = Qwen4ExpHCWindow.interleaveFactors(sc, bc)
                        try checkedEval(fc)
                        rW.append(wc); rS.append(sc); rB.append(bc); rF.append(fc)
                        rC0.append(sa[0]); rN0.append(sa[4]); rT0.append(sa[5])
                        rC1.append(sb[0]); rN1.append(sb[4]); rT1.append(sb[5])
                    }
                    let r = try Qwen4ExpHCPrefillNax.coldRace(pairs: 12, warmup: 2, cutoff: 0.985) { alt in
                        var outs: [MLXArray] = []
                        outs.reserveCapacity(ringCount * 4)
                        for idx in 0 ..< ringCount {
                            if alt {
                                outs.append(contentsOf: candF([rC0[idx], rW[idx], rF[idx], rN0[idx], rT0[idx], rC1[idx], rN1[idx], rT1[idx]]))
                            } else {
                                outs.append(contentsOf: candidate([rC0[idx], rW[idx], rS[idx], rB[idx], rN0[idx], rT0[idx], rC1[idx], rN1[idx], rT1[idx]]))
                            }
                        }
                        return outs
                    }
                    try uf.check()
                    upNote = String(
                        format: "bit-exact, %@ (cold80: factors=%.4f)",
                        r.won ? "selected" : "kept base", r.ratio)
                    return r.won ? candF : nil
                }) ?? nil
                if let pickedF {
                    best = (pickedF, true)
                } else {
                    Qwen4ExpHCWindow.clearUpmixFactorCache()
                }
                FileHandle.standardError.write(
                    Data("[qwen4-hc-pair-upmix-factors] \(upNote)\n".utf8))
            }
            return best
        }
        chosen = selected ?? nil
        if let chosen { launchCacheLock.withLock { pairUpmix8 = chosen } }
    }
}
