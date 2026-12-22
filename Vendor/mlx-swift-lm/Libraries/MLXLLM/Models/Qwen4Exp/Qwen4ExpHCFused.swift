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
        var splitOutput = false
    }

    nonisolated(unsafe) private static var sharedBranchWeight: DType?
    nonisolated(unsafe) private static var sharedBranchLaunches:
        [SharedBranchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var doubleInjectWeight: DType?
    nonisolated(unsafe) private static var splitGDNOutputWeight: DType?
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

    /// Kill: `DARKBLOOM_QWEN4_GDN_HC_SPLIT_OUTPUT=0`.
    private static let splitGDNOutputEnabled = Qwen4ExpPrefillMoE.flag(
        "DARKBLOOM_QWEN4_GDN_HC_SPLIT_OUTPUT")

    static func acceptsSplitGDNOutput(tokens: Int, weight: DType) -> Bool {
        guard splitGDNOutputEnabled, tokens >= 256, tokens.isMultiple(of: 8) else { return false }
        return launchCacheLock.withLock {
            doubleInjectWeight == weight && splitGDNOutputWeight == weight
        }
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

    private static func doubleInjectLaunch(
        tokens: Int, weight: DType, probe: Bool = false, splitOutput: Bool = false
    ) -> MLXFast.MLXFastKernel.Launch? {
        launchCacheLock.withLock {
            guard probe || doubleInjectWeight == weight else { return nil }
            let key = SharedBranchKey(tokens: tokens, weight: weight, splitOutput: splitOutput)
            if let cached = doubleInjectLaunches[key] { return cached }
            var template: [(String, any KernelTemplateArg)] = [
                ("T", DType.bfloat16), ("H", 2048),
            ]
            if splitOutput { template.append(("HALF_ROWS", tokens / 2)) }
            let kernel = splitOutput ? doubleInjectSplitGDNKernel : doubleInjectKernel
            let launch = kernel.prepare(
                template: template,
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
        norm: Qwen4ExpRMSNorm, outputHalves: Qwen4ExpGDNPrefill.OutputHalves? = nil,
        minimumTokens: Int = 128
    ) -> (MLXArray, MLXArray)? {
        let tokens = hyper.dim(1)
        guard doubleInjectEnabled, tokens >= minimumTokens, plan.hidden == 2048, plan.hcCount == 4,
            hyper.dtype == .bfloat16,
            first.branch.dtype == .bfloat16, first.injection.dtype == .bfloat16,
            second.branch.dtype == .bfloat16, second.injection.dtype == .bfloat16
        else { return nil }
        let inverse = scalar(Float(1.0 / Double(plan.hidden)), key: "inv\(plan.hidden)")
        let eps = scalar(norm.eps, key: "eps\(norm.eps.bitPattern)")
        if let halves = outputHalves, acceptsSplitGDNOutput(tokens: tokens, weight: norm.weight.dtype),
            halves.first.dtype == .bfloat16, halves.second.dtype == .bfloat16,
            halves.first.shape == [1, tokens / 2, 2048], halves.second.shape == halves.first.shape,
            let splitLaunch = doubleInjectLaunch(
                tokens: tokens, weight: norm.weight.dtype, splitOutput: true)
        {
            let outputs = splitLaunch([
                hyper, first.branch, first.injection, halves.first, second.injection,
                norm.weight, eps, inverse, halves.second,
            ])
            if outputs.count == 2 { return (outputs[0], outputs[1]) }
        }
        guard let launch = doubleInjectLaunch(tokens: tokens, weight: norm.weight.dtype)
        else { return nil }
        let outputs = launch([
            hyper, first.branch, first.injection, second.branch, second.injection,
            norm.weight, eps, inverse,
        ])
        guard outputs.count == 2 else { return nil }
        return (outputs[0], outputs[1])
    }

    /// Compare both outputs of the double-inject norm using separate GDN
    /// buffers and the incumbent concatenation on the real mixer norm weight.
    static func preCheckSplitGDNOutput(_ norm: Qwen4ExpRMSNorm?) {
        launchCacheLock.withLock { splitGDNOutputWeight = nil }
        guard splitGDNOutputEnabled, let norm, canDoubleInject(tokens: 256, weight: norm.weight.dtype),
            Qwen4ExpGDNPrefill.splitRows, Qwen4ExpGDNPrefill.splitVerified,
            Qwen4ExpGDNPrefill.splitFull, Qwen4ExpGDNHalfOut.verified
        else { return }
        let ok = (try? withError { fault -> Bool in
            for (index, tokens) in [256, 512, 520].enumerated() {
                func sample(_ rows: Int, _ cols: Int, _ seed: Int, scale: Float = 1) -> MLXArray {
                    let key = MLXRandom.key(UInt64(18200 + 10 * index + seed))
                    return (MLXRandom.normal([1, rows, cols], key: key) * scale).asType(.bfloat16)
                }
                guard let joined = doubleInjectLaunch(tokens: tokens, weight: norm.weight.dtype),
                    let split = doubleInjectLaunch(
                        tokens: tokens, weight: norm.weight.dtype, splitOutput: true)
                else { return false }
                let first = sample(tokens / 2, 2048, 3)
                let second = sample(tokens / 2, 2048, 4, scale: 4)
                let base = [
                    sample(tokens, 8192, 0), sample(tokens, 2048, 1), sample(tokens, 4, 2),
                ]
                let tail = [
                    sample(tokens, 4, 5),
                    norm.weight, MLXArray([norm.eps]), MLXArray([Float(1) / 2048]),
                ]
                let reference = joined(base + [concatenated([first, second], axis: 1)] + tail)
                let candidate = split(base + [first] + tail + [second])
                try fault.check()
                guard try Qwen4ExpGDNPrefill.sameBits(candidate, reference) else { return false }
            }
            return true
        }) ?? false
        launchCacheLock.withLock { splitGDNOutputWeight = ok ? norm.weight.dtype : nil }
        FileHandle.standardError.write(
            Data("[qwen4-hc-split-gdn-output] load-time bit check: \(ok ? "passed" : "declined")\n".utf8))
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

    private static let doubleInjectSplitGDNKernel = MLXFast.metalKernel(
        name: "qwen4_hc_prefill_double_inject_split_gdn",
        inputNames: [
            "hyper", "branch1", "inject1", "branch2", "inject2", "weight", "eps", "inv",
            "second_half",
        ],
        outputNames: ["hidden", "normed"],
        source: doubleInjectSource, header: "#define HC_SPLIT_GDN_OUTPUT 1\n",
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
    #ifdef HC_SPLIT_GDN_OUTPUT
    const bool second = tok >= uint(HALF_ROWS);
    const device T* attention = second ? second_half : branch2;
    const uint attention_row = second ? tok - uint(HALF_ROWS) : tok;
    #endif
    T b1[4];
    T b2[4];
    float xs[4][4];
    threadgroup float partials[4 * 16];
    threadgroup float rms[4];
    _Pragma("clang loop unroll(full)")
    for (short i = 0; i < 4; ++i) {
        const size_t boff = size_t(tok) * H + lid * 4 + i;
        b1[i] = branch1[boff];
        #ifdef HC_SPLIT_GDN_OUTPUT
        b2[i] = attention[size_t(attention_row) * H + lid * 4 + i];
        #else
        b2[i] = branch2[boff];
        #endif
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
    // Each thread also owns four adjacent gains. Make these independent
    // reads visible before the threadgroup waits on the row reduction.
    WT gamma[4];
    for (int i = 0; i < 4; ++i) gamma[i] = weight[stream * H + lid * 4 + i];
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
    float partial = simd_sum(total);
    if (lane == 0) {
        shared[simd_gid] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each SIMD group can reconstruct the same sum locally. The 32
    // inputs and their lane order are identical to those of group zero.
    float value = (lane < nsimd) ? shared[lane] : 0.0f;
    float sum = simd_sum(value);
    float mean = sum * inv[0];
    float shifted = mean + eps[0];
    float r = metal::precise::rsqrt(shifted);
    #ifdef HC_WIDE_SUMS
    vec<T, 4> rounded;
    #endif
    for (int i = 0; i < 4; ++i) {
        float scaled = xs[i] * r;
        float factor = 1.0f + static_cast<float>(gamma[i]);
        float out = scaled * factor;
        normed[base + i] = static_cast<T>(out);
    #ifdef HC_WIDE_SUMS
        rounded[i] = T(out);
    #endif
    }
    #ifdef HC_WIDE_SUMS
    // Two adjacent lanes supply the eight rounded inputs. Reproduce
    // the affine projection's eight additions in channel order.
    const uint2 pair = as_type<uint2>(rounded);
    const uint2 other = simd_shuffle_xor(pair, ushort(1));
    if ((lane & 1u) == 0u) {
        const auto next = as_type<vec<T, 4>>(other);
        float total8 = 0.0f;
        for (int i = 0; i < 4; ++i) total8 += float(rounded[i]);
        for (int i = 0; i < 4; ++i) total8 += float(next[i]);
        norm_sums[base / 8u] = total8;
    }
    #endif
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
                ? normHybridFoldKernel(
                    rows: bank.rows, tokenMinor: minor, act: act, downBits: bank.down.bits) : nil
            let groupRows = foldKernel != nil ? foldRows : 4
            let actKernel =
                act && foldKernel == nil
                ? normHybridWideActKernel(rows: bank.rows, tokenMinor: minor) : nil
            let writesAct = act && (foldKernel != nil || actKernel != nil)
            let selectedKernel =
                foldKernel ?? actKernel
                ?? normHybridWideKernel(rows: bank.rows, tokenMinor: minor)
            let hasFold = foldKernel != nil
            let pfw = hasFold ? Qwen4ExpHCFold.prefetch(
                tokens: tokens, downBits: bank.down.bits) : false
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
    static func normHybridFoldKernel(rows: Int, tokenMinor: Bool, act: Bool, downBits: Int = 8)
        -> MLXFast.MLXFastKernel?
    {
        normHybridWideLock.withLock {
            let sixBit = downBits == 6
            let key = rows * 8 + (tokenMinor ? 1 : 0) + (act ? 2 : 0) + (sixBit ? 4 : 0)
            if let kernel = normHybridFoldKernels[key] { return kernel }
            if sixBit, qwen4HCNormHybridFoldSixBitSource(rows: rows) == nil { return nil }
            let source =
                act
                ? qwen4HCNormHybridWideActSource(
                    rows: rows, tokenMinor: tokenMinor, fold: true, downBits: downBits)
                : qwen4HCNormHybridWideOrderedSource(
                    rows: rows, tokenMinor: tokenMinor, fold: true, downBits: downBits)
            let kernel = source.map {
                MLXFast.metalKernel(
                    name: "qwen4_hc_norm_hybrid_fold\(act ? "_act" : "")\(sixBit ? "_b6" : "")_r\(rows)"
                        + (tokenMinor ? "_tm" : ""),
                    inputNames: [
                        "hyper", "branch", "inject", "weight", "eps", "inv", "down_w", "down_s",
                        "down_b", "inject_w", "inject_s", "inject_b",
                    ],
                    outputNames: ["hidden", "normed", "combined"] + (act ? ["act"] : []),
                    source: $0,
                    header: qwen4HCHybridHeader + qwen4HCNormHybridHeader
                        + (sixBit ? "" : qwen4HCFoldHeader) + (act ? qwen4HCActHeader : ""),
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
func qwen4HCNormHybridWideOrderedSource(
    rows: Int, tokenMinor: Bool, fold: Bool = false, downBits: Int = 8
) -> String {
    let source =
        fold
        ? qwen4HCNormHybridFoldSource(rows: rows, downBits: downBits)
        : qwen4HCNormHybridWideSource(rows: rows)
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
func qwen4HCNormHybridWideActSource(
    rows: Int, tokenMinor: Bool, fold: Bool = false, downBits: Int = 8
) -> String? {
    let source = qwen4HCNormHybridWideOrderedSource(
        rows: rows, tokenMinor: tokenMinor, fold: fold, downBits: downBits)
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
    half4 lo[4], hi[4];
    float scale[4], bias[4];
    _Pragma("clang loop unroll(full)")
    for (int s = 0; s < 4; ++s) {
        const uint row = column + s * 2048;
        const uint2 words = uint2(*(const device packed_uint2*)(w + row * 64 + lane * 2));
        const half4 ev = as_type<half4>((words & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const half4 od = as_type<half4>(((words >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
        lo[s] = half4(ev.x, od.x, ev.y, od.y);
        hi[s] = half4(ev.z, od.z, ev.w, od.w);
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
        const float4 a0 = float4(as_type<vec<T, 4>>(ushort4(a[0])));
        const float4 a1 = float4(as_type<vec<T, 4>>(ushort4(a[1])));
        float sum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) sum += a0[i];
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 4; ++i) sum += a1[i];
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 4; ++s) {
            float accum = 0.0f;
            for (int i = 0; i < 4; ++i) accum += a0[i] * float(lo[s][i]);
            for (int i = 0; i < 4; ++i) accum += a1[i] * float(hi[s][i]);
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
        const uint2 pw = uint2(w[off], w[off + 1]);
        const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const float4 lof(float(ev.x), float(od.x), float(ev.y), float(od.y));
        const float4 hif(float(ev.z), float(od.z), float(ev.w), float(od.w));
        const float scale = float(scales[row * 4 + lane / 8]);
        const float bias = float(biases[row * 4 + lane / 8]);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TOKENS; ++t) {
            // hcu_qdot<8, 8>, then the original one-block accumulation.
            float accum = 0.0f;
            for (int i = 0; i < 4; ++i) accum += xv[t][i] * lof[i];
            for (int i = 0; i < 4; ++i) accum += xv[t][4 + i] * hif[i];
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
        const uint2 pw = uint2(w[off], w[off + 1]);
        const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const float4 lof(float(ev.x), float(od.x), float(ev.y), float(od.y));
        const float4 hif(float(ev.z), float(od.z), float(ev.w), float(od.w));
        const float scale = float(scales[row * 4 + lane / 8]);
        const float bias = float(biases[row * 4 + lane / 8]);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < 2; ++t) {
            if (first + t >= TOKENS) continue;
            // hcu_qdot<8, 8>, then the original one-block accumulation.
            float accum = 0.0f;
            for (int i = 0; i < 4; ++i) accum += xv[t][i] * lof[i];
            for (int i = 0; i < 4; ++i) accum += xv[t][4 + i] * hif[i];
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
            float4 q[R][N / 4];
            float s[R], bias[R];
            for (int r = 0; r < R; ++r) {
                const uint p = (row0 + r) * 8192 + col;
                if (N == 8) {
                    const uint2 pw = uint2(*(const device packed_uint2*)(w + (p >> 2u)));
                    const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
                    const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                    q[r][0] = float4(float(ev.x), float(od.x), float(ev.y), float(od.y));
                    q[r][N / 4 - 1] = float4(float(ev.z), float(od.z), float(ev.w), float(od.w));
                } else {
                    const uint pw1 = w[p >> 2u];
                    const half2 ev = as_type<half2>((pw1 & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                    const half2 od = as_type<half2>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                    q[r][0] = float4(float(ev.x), float(od.x), float(ev.y), float(od.y));
                }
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

// `hc_window_project` over four left-to-right K passes with 8 SIMD groups and two down rows a
// threadgroup (the pair launch's layout, one window): `W * 16 * 32` floats of staging instead of
// `W * 62 * 32`. Each output adds the same block terms from zero in increasing K order.
private let windowProjection4PHeader = """

    using namespace metal;
    template <typename T, int W, int N, int R>
    inline void hc_window_project_4p(
        const device T* x, const device uint* w, const device T* scales,
        const device T* biases, device T* combined, device T* act,
        threadgroup float* partial, uint row0, uint sg, uint lane) {
        constexpr int PASSES = 4;
        constexpr int blocks = 8192 / (32 * N);
        constexpr int PBLOCKS = blocks / PASSES;
        constexpr int STEP = PBLOCKS / 8;
        constexpr int OUTS = W * R;
        static_assert(STEP * 8 * PASSES == blocks && OUTS * PBLOCKS <= W * 16, "HC 4p staging");
        static_assert(alignof(packed_ushort4) == 2 && alignof(packed_uint2) == 4, "unaligned views");
        float acc[OUTS] = {};
        for (int p = 0; p < PASSES; ++p) {
            half4 qh[STEP][R][N / 4];
            float sa[STEP][R], ba[STEP][R];
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < STEP; ++u) {
                const uint col = (uint(p * PBLOCKS + int(sg) * STEP + u) * 32u + lane) * uint(N);
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < R; ++r) {
                    const uint pos = (row0 + uint(r)) * 8192u + col;
                    if (N == 8) {
                        const uint2 pw = uint2(*(const device packed_uint2*)(w + (pos >> 2u)));
                        const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
                        const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                        qh[u][r][0] = half4(ev.x, od.x, ev.y, od.y);
                        qh[u][r][N / 4 - 1] = half4(ev.z, od.z, ev.w, od.w);
                    } else {
                        const uint pw1 = w[pos >> 2u];
                        const half2 ev = as_type<half2>((pw1 & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                        const half2 od = as_type<half2>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                        qh[u][r][0] = half4(ev.x, od.x, ev.y, od.y);
                    }
                    sa[u][r] = float(scales[pos >> 6u]);
                    ba[u][r] = float(biases[pos >> 6u]);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < STEP; ++u) {
                const uint lb = sg * uint(STEP) + uint(u);
                const uint col = ((uint(p * PBLOCKS) + lb) * 32u + lane) * uint(N);
                _Pragma("clang loop unroll(full)")
                for (int t = 0; t < W; ++t) {
                    const device packed_ushort4* a = (const device packed_ushort4*)(x + t * 8192 + col);
                    float4 xv[N / 4];
                    float sum = 0.0f;
                    for (int j = 0; j < N / 4; ++j) {
                        xv[j] = float4(as_type<vec<T, 4>>(ushort4(a[j])));
                        for (int k = 0; k < 4; ++k) sum += xv[j][k];
                    }
                    for (int r = 0; r < R; ++r) {
                        float dot = 0.0f;
                        for (int j = 0; j < N / 4; ++j) {
                            for (int k = 0; k < 4; ++k) dot += xv[j][k] * float(qh[u][r][j][k]);
                        }
                        partial[(uint(t * R + r) * uint(PBLOCKS) + lb) * 32u + lane] =
                            sa[u][r] * dot + sum * ba[u][r];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint out = sg; out < uint(OUTS); out += 8u) {
                for (int i = 0; i < PBLOCKS; ++i) {
                    acc[out] += partial[(out * uint(PBLOCKS) + uint(i)) * 32u + lane];
                }
            }
            if (p + 1 < PASSES) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint out = sg; out < uint(OUTS); out += 8u) {
            const float v = simd_sum(acc[out]);
            if (lane == 0u) {
                const uint token = out / uint(R);
                const uint row = row0 + out % uint(R);
                const T value = T(v);
                combined[token * 260 + (N == 8 ? 0 : 256) + row] = value;
                if (N == 8) act[token * 256 + row] = hca_activate(value);
            }
        }
    }
    """

private let windowProjection4PSource = """
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float partial[TOKENS * 16 * 32];
    if (tg < 4) {
        hc_window_project_4p<T, TOKENS, 4, 1>(x, inject_w, inject_s, inject_b,
            combined, act, partial, tg, sg, lane);
    } else {
        hc_window_project_4p<T, TOKENS, 8, 2>(x, down_w, down_s, down_b,
            combined, act, partial, 2 * (tg - 4), sg, lane);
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
                    float4 q[R][N / 4];
                    float s[R], bias[R];
                    for (int r = 0; r < R; ++r) {
                        const uint p = (row0 + r) * 8192 + col;
                        if (N == 8) {
                            const uint2 pw = uint2(*(const device packed_uint2*)(w + (p >> 2u)));
                            const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
                            const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                            q[r][0] = float4(float(ev.x), float(od.x), float(ev.y), float(od.y));
                            q[r][N / 4 - 1] = float4(float(ev.z), float(od.z), float(ev.w), float(od.w));
                        } else {
                            const uint pw1 = w[p >> 2u];
                            const half2 ev = as_type<half2>((pw1 & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                            const half2 od = as_type<half2>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                            q[r][0] = float4(float(ev.x), float(od.x), float(ev.y), float(od.y));
                        }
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
                    uint qa[step][R][N / 4];
                    float sa[step][R], ba[step][R];
                    _Pragma("clang loop unroll(full)")
                    for (int u = 0; u < step; ++u) {
                        const uint col = ((sg * step + u) * 32 + lane) * N;
                        for (int r = 0; r < R; ++r) {
                            const uint p = (row0 + r) * 8192 + col;
                            if (N == 8) {
                                const uint2 pw = uint2(*(const device packed_uint2*)(w + (p >> 2u)));
                                qa[u][r][0] = pw.x;
                                qa[u][r][N / 4 - 1] = pw.y;
                            } else {
                                qa[u][r][0] = w[p >> 2u];
                            }
                            sa[u][r] = float(scales[p / 64]);
                            ba[u][r] = float(biases[p / 64]);
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int u = 0; u < step; ++u) {
                        const uint b = sg * step + u;
                        const uint col = (b * 32 + lane) * N;
                        float4 q[R][N / 4];
                        float s[R], bias[R];
                        for (int r = 0; r < R; ++r) {
                            if (N == 8) {
                                const uint2 pw = uint2(qa[u][r][0], qa[u][r][N / 4 - 1]);
                                const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
                                const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                                q[r][0] = float4(float(ev.x), float(od.x), float(ev.y), float(od.y));
                                q[r][N / 4 - 1] = float4(float(ev.z), float(od.z), float(ev.w), float(od.w));
                            } else {
                                const uint pw1 = qa[u][r][0];
                                const half2 ev = as_type<half2>((pw1 & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                                const half2 od = as_type<half2>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                                q[r][0] = float4(float(ev.x), float(od.x), float(ev.y), float(od.y));
                            }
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

    func window(rows: Int) -> Window? {
        guard let ready = lock.withLock({ prepared }), ready.device == Device.defaultDevice(),
            !Self.overridden
        else { return nil }
        return ready.windows[rows]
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

    /// The 4-pass, 8-group window projection (`windowProjection4PHeader`), bit-checked against
    /// the folded launch and raced at load per width. Kill: `DARKBLOOM_QWEN4_HC_WINDOW_4P=0`.
    static let fourPassEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_WINDOW_4P")
    private static let fourPassKernel = MLXFast.metalKernel(
        name: "qwen4_hc_window_projection_4p",
        inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        outputNames: ["combined", "act"], source: windowProjection4PSource,
        header: qwen4HCActHeader + windowProjection4PHeader,
        ensureRowContiguous: true)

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
            // The 4-pass shape, unless a small-rows shape was set explicitly.
            if fourPassEnabled,
                Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SMALL_MIXER_\(width)"] == nil
            {
                let four = Window(
                    tokens: width, weightType: wt, norm: trial.norm,
                    project: fourPassKernel.prepare(
                        template: [("T", DType.bfloat16), ("TOKENS", width)],
                        grid: (256, 132, 1), threadGroup: (256, 1, 1),
                        outputShapes: [shapes[2], shapes[3]], outputDTypes: [.bfloat16, .bfloat16]))
                let exact = Qwen4ExpSmallRows.passes {
                    for (_, x) in samples {
                        guard try Qwen4ExpSmallRows.same(four(x), trial(x)) else { return false }
                    }
                    return true
                }
                var won = false
                if exact {
                    let incumbent = chosen
                    won = (try? withError { raceError -> Bool in
                        let r = try Qwen4ExpKernelChoice.preferAlternative(
                            "HC window 4p rows=\(width)", outputs: 4
                        ) { alternative, i in
                            let out = alternative ? four(samples[i].1) : incumbent(samples[i].1)
                            try raceError.check()
                            return out
                        }
                        try raceError.check()
                        return r
                    }) ?? false
                    if won { chosen = four }
                }
                FileHandle.standardError.write(Data(
                    "[qwen4-hc-window-4p] rows=\(width) \(exact ? (won ? "bit-exact, selected" : "bit-exact, kept") : "DIFFERENT or failed, off")\n".utf8))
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
    __attribute__((always_inline)) inline void hc_pair_load(
        const device uint* w, const device T* scales, const device T* biases,
        uint row0, uint col, thread half4 (&q)[R][N / 4], thread float (&s)[R], thread float (&b)[R]) {
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R; ++r) {
            const uint pos = (row0 + uint(r)) * 8192u + col;
            if (N == 8) {
                const uint2 pw = uint2(*(const device packed_uint2*)(w + pos / 4u));
                const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
                const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                q[r][0] = half4(ev.x, od.x, ev.y, od.y);
                q[r][1] = half4(ev.z, od.z, ev.w, od.w);
            } else {
                const uint pw1 = w[pos / 4u];
                const half2 ev = as_type<half2>((pw1 & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                const half2 od = as_type<half2>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                q[r][0] = half4(ev.x, od.x, ev.y, od.y);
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
            half4 qa[HOIST ? STEP : 1][R][N / 4];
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
                half4 q[R][N / 4];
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
                            for (int k = 0; k < 4; ++k) dot += xv[j][k] * float(q[r][j][k]);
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

        /// A's and B's twelve window inputs (same bank) -> each window's four.
        func callAsFunction(_ a: [MLXArray], _ b: [MLXArray]) -> ([MLXArray], [MLXArray])? {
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
            let launch = Qwen4ExpHCFused.pairUpmixLaunch()
        else { return nil }
        slot.upSpent = true
        let shapes = [[1, 4, 260], [1, 4, 8192], [1, 4, 256]]
        for (j, k) in [0, 4, 5].enumerated() {
            guard x[k].shape == shapes[j], x[k].dtype == .bfloat16 else { return nil }
        }
        let out = launch(x + [b[2], b[1], b[3]])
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
        return faster ? pair : nil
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

    nonisolated(unsafe) private static var pairUpmix8: MLXFast.MLXFastKernel.Launch?

    static func pairUpmixLaunch() -> MLXFast.MLXFastKernel.Launch? {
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
        half4 lo[4], hi[4];
        float scale[4], bias[4];
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 4; ++s) {
            const uint row = column + uint(s) * 2048u;
            const uint2 words = uint2(*(const device packed_uint2*)(w + row * 64u + lane * 2u));
            const half4 ev = as_type<half4>((words & 0x00ff00ffu) | 0x64006400u) - half(1024);
            const half4 od = as_type<half4>(((words >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
            lo[s] = half4(ev.x, od.x, ev.y, od.y);
            hi[s] = half4(ev.z, od.z, ev.w, od.w);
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
                const float4 a0 = float4(as_type<vec<T, 4>>(ushort4(a[0])));
                const float4 a1 = float4(as_type<vec<T, 4>>(ushort4(a[1])));
                float sum = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) sum += a0[i];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 4; ++i) sum += a1[i];
                _Pragma("clang loop unroll(full)")
                for (int s = 0; s < 4; ++s) {
                    float accum = 0.0f;
                    for (int i = 0; i < 4; ++i) accum += a0[i] * float(lo[s][i]);
                    for (int i = 0; i < 4; ++i) accum += a1[i] * float(hi[s][i]);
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

    /// After `preCheckQuadUpmix`. The pair launch beside two width-4 quad
    /// launches on each real up bank (A and B: fresh inputs on the same
    /// bank), kept only if all four outputs match bit for bit on every bank
    /// and it is faster (`preferAlternative`). Its own error scope: a compile
    /// or check failure leaves the two quad launches.
    static func preCheckPairUpmix8(_ mixers: [Qwen4ExpGatedResidual]) {
        launchCacheLock.withLock { pairUpmix8 = nil }
        var chosen: MLXFast.MLXFastKernel.Launch? = nil
        defer {
            FileHandle.standardError.write(
                Data("[qwen4-hc-pair] upmix pair8 \(chosen != nil ? "on" : "off")\n".utf8))
        }
        guard Qwen4ExpHCWindow.pairEnabled, Qwen4ExpHCWindow.pairFixedEnabled, pairUpmixEnabled,
            Device.defaultDevice().deviceType == .gpu, !mixers.isEmpty,
            let quad = quadUpmixLaunch(tokens: 4)
        else { return }
        let selected = try? withError { error -> MLXFast.MLXFastKernel.Launch? in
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
            return faster ? candidate : nil
        }
        chosen = selected ?? nil
        if let chosen { launchCacheLock.withLock { pairUpmix8 = chosen } }
    }

    // MARK: Wide copy HC (W=16/32: 1x weight read, 48/52/61 GPR, 0 B spill, 16/0 KiB TGP)
    static let wideHCMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_HC_FUSE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return r == "force" ? "force" : (["0", "off", "false"].contains(r ?? "") ? "off" : "race")
    }()
    /// A local table of immutable HC down weights. Retain the selected
    /// summed launch as the fallback for missing or replaced weights.
    struct WideDown {
        typealias Bank = Qwen4ExpWideWindow.MatrixBank
        let bank: Bank
        let width: Int
        let shape: [Int]  // rows and columns of a tile, in blocks of eight
        let launch: MLXFast.MLXFastKernel.Launch
        /// A split launch's own per-tile arrival counters and partial sums (inputs it writes).
        var state: [MLXArray] = []

        func callAsFunction(_ a: [MLXArray]) -> [MLXArray]? {
            guard bank.stream == .default, a.count == 8,
                a[0].shape == [1, width, 8192], a[0].dtype == .bfloat16,
                a[7].shape == [width, 1024], a[7].dtype == .float32,
                let key = Bank.key(a[1], a[2], a[3]), let table = bank.entries[key]
            else { return nil }
            return launch([a[0], table[0], table[1], a[4], a[5], a[6], a[7]] + state)
        }

        static func prepare(_ mixers: [Qwen4ExpGatedResidual], up: Bool = false) -> Bank? {
            guard wideSumsEnabled, wideLanesEnabled, wideHCSplit,
                Qwen4ExpPrefillMoE.flag(up ? "DARKBLOOM_QWEN4_HC_UP_FRAGMENTS" : "DARKBLOOM_QWEN4_HC_DOWN_FRAGMENTS"),
                Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_Q8_FRAGMENTS"),
                Bank.verifiedOrder()
            else { return nil }
            let weights = mixers.compactMap { m -> (QuantizedLinear, MLXArray)? in
                guard let q = (up ? m.inputMixWeightUp : m.inputMixWeightDown) as? QuantizedLinear,
                    let b = q.biases else { return nil }
                return (q, b)
            }
            guard weights.count == mixers.count else { return nil }
            return try? withError { fault -> Bank? in
                let table = try Bank.pack(weights, k: up ? 256 : 8192, n: up ? 8192 : 256)
                try fault.check()
                return table
            }
        }

        // Check the projection, the rounded sigmoid product and its FP32
        // sums before the existing complete HC checks and timing comparison.
        func agrees(_ mixers: [Qwen4ExpGatedResidual], inputs: [MLXArray],
                    using scalar: MLXFast.MLXFastKernel.Launch) -> Bool {
            guard !inputs.isEmpty,
                let sample = mixers.compactMap({ $0.blockInjectWeight as? QuantizedLinear }).first
            else { return false }
            let pass = try? withError { fault -> Bool in
                for (i, m) in mixers.enumerated() {
                    guard let q = m.inputMixWeightDown as? QuantizedLinear, let b = q.biases
                    else { return false }
                    let inj = m.blockInjectWeight as? QuantizedLinear ?? sample
                    guard inj.bits == 8, inj.groupSize == 64, inj.mode == .affine,
                        inj.weight.shape == [4, 2048], inj.weight.dtype == .uint32,
                        inj.scales.shape == [4, 128], inj.scales.dtype == .bfloat16,
                        let bias = inj.biases, bias.shape == inj.scales.shape, bias.dtype == .bfloat16
                    else { return false }
                    let x = inputs[i % inputs.count]
                    let gamma = m.hcNorm.weight
                    let norm = wideNormLaunch(tokens: width, weight: gamma.dtype, residual: false, sums: true)
                    let (inv, eps) = decodeConstants(hidden: 2048, eps: m.hcNorm.eps, short: false)
                    let n = norm([x, x, x, gamma, eps, inv])
                    guard n.count == 3 else { return false }
                    let a = [n[1], q.weight, q.scales, b, inj.weight, inj.scales, bias, n[2]]
                    guard let next = self(a), next.count == 3 else { return false }
                    let old = scalar(a)
                    guard old.count == 3 else { return false }
                    let equal = old.indices.map { j in
                        let dt: DType = j == 2 ? .uint32 : .uint16
                        return arrayEqual(old[j].view(dtype: dt), next[j].view(dtype: dt))
                    }
                    try checkedEval(equal)
                    try fault.check()
                    if !equal.allSatisfy({ $0.item(Bool.self) }) { return false }
                }
                return true
            }
            return pass == true
        }

        static let injectKernel = MLXFast.metalKernel(
            name: "qwen4_hc_down_fragments_single",
            inputNames: ["x", "w", "params", "inject_w", "inject_s", "inject_b", "sums"],
            outputNames: ["combined", "act", "act_sums"], source: Bank.dotSource,
            header: "#include <metal_simdgroup_matrix>\n#define HC_DOWN_FRAGMENTS 1\n#define HC_SPLIT_INJECTION 1\n"
                + sumsDefine + wideLaneHeader, ensureRowContiguous: true)

        static let kernel = MLXFast.metalKernel(
            name: "qwen4_hc_down_fragments",
            inputNames: ["x", "w", "params", "inject_w", "inject_s", "inject_b", "sums"],
            outputNames: ["combined", "act", "act_sums"], source: Bank.dotSource,
            header: "#include <metal_simdgroup_matrix>\n#define HC_DOWN_FRAGMENTS 1\n"
                + sumsDefine + wideLaneHeader, ensureRowContiguous: true)

        /// The same statements with the injection rows' loop unrolled by four (after bdf51c17).
        static let unrolledKernel = MLXFast.metalKernel(
            name: "qwen4_hc_down_fragments_u4",
            inputNames: ["x", "w", "params", "inject_w", "inject_s", "inject_b", "sums"],
            outputNames: ["combined", "act", "act_sums"], source: Bank.dotSource,
            header: "#include <metal_simdgroup_matrix>\n#define HC_DOWN_FRAGMENTS 1\n"
                + sumsDefine + wideLaneHeader.replacingOccurrences(of: "unroll(disable)", with: "unroll_count(4)"), ensureRowContiguous: true)
        /// `DARKBLOOM_QWEN4_HC_DOWN_UNROLLED=0`: not offered.
        static let unrolledEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_DOWN_UNROLLED")

        /// Same products, order and outputs as `kernel`, scheduled differently: output panels
        /// ahead of token tiles in the block index, or the K loop unrolled by two. Nil when the
        /// shared source no longer has the expected lines.
        static let panelsFirstKernel = tunedKernel(
            "qwen4_hc_down_fragments_panels",
            [("(id%(W/(8*P)))*P", "(id/(N/(8*Q)))*P"), ("(id/(W/(8*P)))*Q", "(id%(N/(8*Q)))*Q")])
        static let unroll2Kernel = tunedKernel(
            "qwen4_hc_down_fragments_unroll2",
            [("#pragma clang loop unroll(disable)", "#pragma clang loop unroll_count(2)")])

        // Adjacent jobs advance through a short run of output panels, then one token tile.
        // Both widths use P=Q=1, so the 32 panels divide into complete runs.
        static let panels8Kernel = groupedPanels(8)
        static let panels4Kernel = groupedPanels(4)

        private static func groupedPanels(_ span: Int) -> MLXFast.MLXFastKernel? {
            tunedKernel("qwen4_hc_down_fragments_grouped_\(span)", [
                ("const uint xi = (id%(W/(8*P)))*P;",
                 "constexpr uint tiles=W/(8*P);\nconst uint xi=((id/\(span)u)%tiles)*P;"),
                ("(id/(W/(8*P)))*Q", "((id/(\(span)u*tiles))*\(span)u+(id%\(span)u))*Q"),
                ("#pragma clang loop unroll(disable)", "#pragma clang loop unroll_count(2)")
            ])
        }

        private static func tunedKernel(_ name: String, _ edits: [(String, String)]) -> MLXFast.MLXFastKernel? {
            var source = Bank.dotSource
            for (old, new) in edits {
                guard source.components(separatedBy: old).count == 2 else { return nil }
                source = source.replacingOccurrences(of: old, with: new)
            }
            return MLXFast.metalKernel(
                name: name,
                inputNames: ["x", "w", "params", "inject_w", "inject_s", "inject_b", "sums"],
                outputNames: ["combined", "act", "act_sums"], source: source,
                header: "#include <metal_simdgroup_matrix>\n#define HC_DOWN_FRAGMENTS 1\n"
                    + sumsDefine + wideLaneHeader, ensureRowContiguous: true)
        }

        /// `small`: the 1x4 (24 rows) or 1x1 (104 and 128 rows) output tiles of the extra
        /// `small_fragments` candidate; otherwise the original tiles.
        /// `tile`: another shape, for the race in `prepareWideHC`.
        /// `tuned`: one of the rescheduled kernels above (iwantaname21), else the base kernel
        /// (`unrolled`: the injection loop unrolled by four).
        static func make(
            _ w: Int, bank: Bank, small: Bool = false, tile: (p: Int, q: Int)? = nil, unrolled: Bool = false,
            tuned: MLXFast.MLXFastKernel? = nil, split: Bool = false
        ) -> WideDown? {
            guard bank.k == 8192, bank.n == 256, w >= 24, w <= 128, w % 8 == 0,
                !small || smallFragmentWidths.contains(w), !split || (w == 24 && small && tile == nil) else { return nil }
            let p = tile?.p ?? (small ? 1 : (w == 24 ? 3 : (w % 16 == 0 ? 2 : 1)))
            let q = tile?.q ?? (small ? (w == 24 ? (split ? 2 : 4) : 1) : (p == 3 ? 1 : (p == 2 ? 2 : 4)))
            let blocks = (split ? w / 2 : (w + 31) / 32) + (w / (8 * p)) * (256 / (8 * q))
            let launch = (split ? injectKernel : (tuned ?? (unrolled ? unrolledKernel : kernel))).prepare(
                template: [("T", DType.bfloat16), ("W", w), ("K", 8192), ("N", 256), ("P", p), ("Q", q)],
                grid: (32, blocks * 8, 1), threadGroup: (32, 8, 1),
                outputShapes: [[1, w, 260], [1, w, 256], [w, 32]],
                outputDTypes: [.bfloat16, .bfloat16, .float32])
            return WideDown(bank: bank, width: w, shape: [p, q], launch: launch)
        }

        /// `DARKBLOOM_QWEN4_HC_DOWN_SPLITK=0` drops the extra down launches below; `=force` serves the
        /// first bit-exact one at each width without timing it.
        static let extraEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_DOWN_SPLITK")
        static let extraForced = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_DOWN_SPLITK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "force"
        /// The wide set race times all mixers in one evaluation, chained;
        /// `DARKBLOOM_QWEN4_WIDE_HC_CHAINED=0` times one mixer per evaluation.
        static let chainedRace = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_HC_CHAINED")
        /// The extra down launches offered beside the chosen set's own, per width:
        /// (p, q, s) = p x q output tiles of 8 x 8, s threadgroups per tile.
        static let offeredShapes: [Int: [(Int, Int, Int)]] = [
            24: [(3, 1, 1)], 104: [(1, 2, 4), (1, 2, 1)], 128: [(1, 2, 8), (1, 2, 1)],
        ]
        /// The injection rows' loop unrolled by four: the same statements in the same order.
        private static let unrolledHeader = "#include <metal_simdgroup_matrix>\n#define HC_DOWN_FRAGMENTS 1\n"
            + sumsDefine + wideLaneHeader.replacingOccurrences(of: "unroll(disable)", with: "unroll_count(4)")

        // S threadgroups share one output tile, each with 8/S of its SIMD groups. Every SIMD
        // group runs the loop of `dotSource` unchanged: its own channel blocks and four partial
        // sums. The tile's last threadgroup to arrive adds the eight group sums in the order of
        // `dotSource`, writes the outputs and sets the tile's counter back to zero.
        private static let splitHead = """
            constexpr int Seg = 1, Out = P*Q, G = 8/S;
            static_assert(W%(8*P)==0 && N%(8*Q)==0 && P*Q<=4 && K%256==0 && (S==2 || S==4 || S==8), "layout");
            const uint lane = thread_index_in_simdgroup;
            const uint sgi = simdgroup_index_in_threadgroup;
            constexpr uint injectGroups = (W+4*G-1)/(4*G);
            const uint group = threadgroup_position_in_grid.y;
            if (group < injectGroups) {
                const uint t = (group*uint(G) + sgi)*4u;
                if (t < W) {
                    hc_lane_project<T,4,256,4,4>(x, inject_w, inject_s, inject_b,
                        combined, act, sums, act_sums, 0u, t, lane);
                }
                return;
            }
            const uint tile = (group - injectGroups) / uint(S);
            const uint slice = (group - injectGroups) % uint(S);
            const uint sid = slice*uint(G) + sgi;
            const uint xi = (tile%(W/(8*P)))*P;
            const uint wi = (tile/(W/(8*P)))*Q;

            """
        private static let splitJoin = """

            threadgroup float2 parts[G*Out*32];
            threadgroup uint tile_last;
            coherent(device) device float2* partial = (coherent(device) device float2*)(scratch);
            device atomic_uint* arrived = (device atomic_uint*)(counters);
            #pragma clang loop unroll(full)
            for (int o=0; o<Out; ++o) {
                const float2 lo = acc[o][0] + acc[o][1];
                const float2 hi = acc[o][2] + acc[o][3];
                parts[(sgi*Out+o)*32+lane] = lo+hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (int o=0; o<Out; ++o) {
                if (uint(o) % uint(G) != sgi) continue;
                float2 p[4];
                #pragma clang loop unroll(full)
                for (int g=0; g<G; g++) p[g] = parts[(g*Out+o)*32+lane];
                float2 v = p[0];
                if constexpr (G == 4) v = (p[0]+p[1]) + (p[2]+p[3]);
                else if constexpr (G == 2) v = p[0]+p[1];
                partial[((tile*uint(S) + slice)*uint(Out) + uint(o))*32u + lane] = v;
            }
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            threadgroup_barrier(mem_flags::mem_device);
            if (sgi == 0u && lane == 0u)
                tile_last = atomic_fetch_add_explicit(&arrived[tile], 1u, memory_order_relaxed) == uint(S-1) ? 1u : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tile_last == 0u) return;
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            #pragma clang loop unroll(full)
            for (int o=0; o<Out; ++o) {
                if (uint(o) % uint(G) != sgi) continue;
                float2 sv[8];
                #pragma clang loop unroll(full)
                for (int s=0; s<S; s++) sv[s] = partial[((tile*uint(S) + uint(s))*uint(Out) + uint(o))*32u + lane];
                float2 lo, hi;
                if constexpr (S == 2) { lo = sv[0]; hi = sv[1]; }
                else if constexpr (S == 4) { lo = sv[0]+sv[1]; hi = sv[2]+sv[3]; }
                else { lo = (sv[0]+sv[1]) + (sv[2]+sv[3]); hi = (sv[4]+sv[5]) + (sv[6]+sv[7]); }
                const uint row = (xi+uint(o)/Q)*8u+i;
                const uint col = (wi+uint(o)%Q)*8u+j;

            """
        private static let splitTail = """

            }
            if (sgi == 0u && lane == 0u) atomic_store_explicit(&arrived[tile], 0u, memory_order_relaxed);
            """
        /// `dotSource`'s loop and output statements between the split's own lines; nil when
        /// either piece is missing.
        static let splitKernel: MLXFast.MLXFastKernel? = {
            let dot = Bank.dotSource
            guard let a = dot.range(of: "const uint i = ((lane/4)&4)+((lane/2)%4);"),
                let b = dot.range(of: "// First two stages of the original butterfly", range: a.upperBound ..< dot.endIndex),
                let c = dot.range(of: "const bfloat2 value = bfloat2(lo+hi);", range: b.upperBound ..< dot.endIndex),
                let d = dot.range(of: "#elif defined(Q8_ORDERED_MIX)", range: c.upperBound ..< dot.endIndex)
            else { return nil }
            let source = splitHead + String(dot[a.lowerBound ..< b.lowerBound]) + splitJoin
                + String(dot[c.lowerBound ..< d.lowerBound]) + splitTail
            return MLXFast.metalKernel(
                name: "qwen4_hc_down_split",
                inputNames: ["x", "w", "params", "inject_w", "inject_s", "inject_b", "sums", "counters", "scratch"],
                outputNames: ["combined", "act", "act_sums"], source: source,
                header: unrolledHeader, ensureRowContiguous: true, mutableInputs: ["counters", "scratch"])
        }()

        /// The split launch for `w` rows: `p` x `q` tiles, `s` threadgroups per tile, its own
        /// counters and partial sums (the launches that share them run one after another).
        static func makeSplit(_ w: Int, bank: Bank, p: Int, q: Int, s: Int) -> WideDown? {
            guard extraEnabled, let kernel = splitKernel, bank.k == 8192, bank.n == 256,
                w >= 24, w <= 128, w % (8 * p) == 0, 256 % (8 * q) == 0, p * q <= 4, [2, 4, 8].contains(s)
            else { return nil }
            let g = 8 / s, tiles = (w / (8 * p)) * (256 / (8 * q))
            let launch = kernel.prepare(
                template: [("T", DType.bfloat16), ("W", w), ("K", 8192), ("N", 256), ("P", p), ("Q", q), ("S", s)],
                grid: (32, ((w + 4 * g - 1) / (4 * g) + s * tiles) * g, 1), threadGroup: (32, g, 1),
                outputShapes: [[1, w, 260], [1, w, 256], [w, 32]],
                outputDTypes: [.bfloat16, .bfloat16, .float32])
            let state = [MLXArray([UInt32](repeating: 0, count: tiles)),
                         MLXArray([Float](repeating: 0, count: tiles * s * p * q * 64))]
            return WideDown(bank: bank, width: w, shape: [p, q], launch: launch, state: state)
        }

        /// The original launch with `p` x `q` tiles and the injection loop unrolled by four.
        static func makeUnrolled(_ w: Int, bank: Bank, p: Int, q: Int) -> WideDown? {
            guard extraEnabled, bank.k == 8192, bank.n == 256, w >= 24, w <= 128,
                w % (8 * p) == 0, 256 % (8 * q) == 0, p * q <= 4
            else { return nil }
            let blocks = (w + 31) / 32 + (w / (8 * p)) * (256 / (8 * q))
            let launch = unrolledKernel.prepare(
                template: [("T", DType.bfloat16), ("W", w), ("K", 8192), ("N", 256), ("P", p), ("Q", q)],
                grid: (32, blocks * 8, 1), threadGroup: (32, 8, 1),
                outputShapes: [[1, w, 260], [1, w, 256], [w, 32]],
                outputDTypes: [.bfloat16, .bfloat16, .float32])
            return WideDown(bank: bank, width: w, shape: [p, q], launch: launch)
        }

        /// The down launch's inputs for each mixer: the normalized input and its sums, evaluated.
        static func arguments(_ mixers: [Qwen4ExpGatedResidual], inputs: [MLXArray], width: Int) -> [[MLXArray]]? {
            guard !inputs.isEmpty,
                let sample = mixers.compactMap({ $0.blockInjectWeight as? QuantizedLinear }).first
            else { return nil }
            var all = [[MLXArray]]()
            for (i, m) in mixers.enumerated() {
                guard let q = m.inputMixWeightDown as? QuantizedLinear, let b = q.biases else { return nil }
                let inj = m.blockInjectWeight as? QuantizedLinear ?? sample
                guard inj.bits == 8, inj.groupSize == 64, inj.mode == .affine,
                    inj.weight.shape == [4, 2048], inj.weight.dtype == .uint32,
                    inj.scales.shape == [4, 128], inj.scales.dtype == .bfloat16,
                    let bias = inj.biases, bias.shape == inj.scales.shape, bias.dtype == .bfloat16
                else { return nil }
                let x = inputs[i % inputs.count]
                let gamma = m.hcNorm.weight
                let norm = wideNormLaunch(tokens: width, weight: gamma.dtype, residual: false, sums: true)
                let (inv, eps) = decodeConstants(hidden: 2048, eps: m.hcNorm.eps, short: false)
                let n = norm([x, x, x, gamma, eps, inv])
                guard n.count == 3 else { return nil }
                all.append([n[1], q.weight, q.scales, b, inj.weight, inj.scales, bias, n[2]])
            }
            eval(all.flatMap { [$0[0], $0[7]] })
            return all
        }

        /// Every mixer's launch in one evaluation, as decode issues them, each compared bit for
        /// bit with the scalar launch; then no tile may be left counted.
        func agreesAtOnce(_ mixers: [Qwen4ExpGatedResidual], inputs: [MLXArray],
                          using scalar: MLXFast.MLXFastKernel.Launch) -> Bool {
            let pass = try? withError { fault -> Bool in
                guard let args = Self.arguments(mixers, inputs: inputs, width: width) else { return false }
                let next = args.compactMap { self($0) }
                guard next.count == args.count, next.allSatisfy({ $0.count == 3 }) else { return false }
                try checkedEval(next.flatMap { $0 })
                try fault.check()
                for (a, n) in zip(args, next) {
                    let old = scalar(a)
                    guard old.count == 3 else { return false }
                    let equal = old.indices.map { j in
                        let dt: DType = j == 2 ? .uint32 : .uint16
                        return arrayEqual(old[j].view(dtype: dt), n[j].view(dtype: dt))
                    }
                    try checkedEval(equal)
                    try fault.check()
                    if !equal.allSatisfy({ $0.item(Bool.self) }) { return false }
                }
                return idle
            }
            return pass == true
        }

        /// No tile left counted: a split launch's counters all read zero.
        var idle: Bool { state.first.map { $0.asArray(UInt32.self).allSatisfy { $0 == 0 } } ?? true }

        /// Microseconds per launch over one evaluation of `args.count` launches, each made to wait
        /// for the one before (its input plus zero times the previous output), as decode issues
        /// them: the host cost of one evaluation is shared by all launches.
        func chained(_ args: [[MLXArray]]) -> Double? {
            var keep = [MLXArray](), prev: MLXArray? = nil
            for a in args {
                var b = a
                if let prev { b[0] = a[0] + prev * MLXArray(Float(0)).asType(.bfloat16) }
                guard let o = self(b), o.count == 3 else { return nil }
                keep += o
                prev = o[0][0..., 0..., 0 ..< 1]
            }
            let t0 = DispatchTime.now().uptimeNanoseconds
            eval(keep)
            return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e3 / Double(max(1, args.count))
        }
    }

    /// The wide down projection with each output tile divided over `parts` threadgroups (after bdf51c17): the launch of `WideDown` has few and
    /// long threadgroups, about as many as the GPU runs at once two or three times over, and waits for the last of them. Each threadgroup
    /// here takes 8 / parts of a tile's SIMD groups, with the loop of `dotSource` unchanged, and stores its partial sums. No threadgroup waits
    /// for another one: the rows pass of the up projection (`Qwen4ExpAccelQ8.lateRowsLaunch`), a launch of its own in any case, adds them.
    struct WideLate {
        typealias Bank = Qwen4ExpWideWindow.MatrixBank
        let bank: Bank
        let width: Int
        let parts: Int
        let down, rows: MLXFast.MLXFastKernel.Launch

        /// `a`: as `WideDown`. The injection's four columns of `combined` [1, W, 260] alone are written, and the outputs of the rows pass.
        func callAsFunction(_ a: [MLXArray]) -> (combined: MLXArray, rows: [MLXArray])? {
            guard bank.stream == .default, a.count == 8,
                a[0].shape == [1, width, 8192], a[0].dtype == .bfloat16,
                a[7].shape == [width, 1024], a[7].dtype == .float32,
                let key = Bank.key(a[1], a[2], a[3]), let table = bank.entries[key]
            else { return nil }
            let d = down([a[0], table[0], table[1], a[4], a[5], a[6], a[7]])
            guard d.count == 2 else { return nil }
            let r = rows([d[1]])
            return r.count == 4 ? (d[0], r) : nil
        }

        /// `DARKBLOOM_QWEN4_HC_DOWN_LATE=0`: not offered. `=force`: serves after its bit checks, whatever its time.
        static let mode = (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_DOWN_LATE"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        /// Rows and columns of a tile in blocks of eight, and the threadgroups that share it.
        static let shapes: [Int: [(p: Int, q: Int, parts: Int)]] = ["0", "off", "false", "no"].contains(mode)
            ? [:] : [104: [(1, 2, 4), (1, 2, 8)], 128: [(1, 2, 4), (1, 2, 8)]]

        static let head = """
            constexpr int Seg = 1, Out = P*Q, G = 8/S;
            static_assert(W%(8*P)==0 && N%(8*Q)==0 && Out<=4 && K%256==0 && (S==2 || S==4 || S==8), "layout");
            const uint lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup;
            constexpr uint injectGroups = (W+4*G-1)/(4*G);
            const uint group = threadgroup_position_in_grid.y;
            if (group < injectGroups) {
                // Four columns a lane: this form writes `combined` alone.
                const uint t = (group*uint(G) + sgi)*4u;
                if (t < uint(W)) hc_lane_project<T,4,256,4,4>(x, inject_w, inject_s, inject_b, combined, combined, sums, partial, 0u, t, lane);
                return;
            }
            const uint tile = (group - injectGroups) / uint(S), slice = (group - injectGroups) % uint(S);
            const uint sid = slice*uint(G) + sgi;
            const uint xi = (tile%(W/(8*P)))*P, wi = (tile/(W/(8*P)))*Q;

            """
        static let tail = """

            threadgroup float2 parts[G*Out*32];
            #pragma clang loop unroll(full)
            for (int o=0; o<Out; ++o) {
                const float2 lo = acc[o][0] + acc[o][1];
                const float2 hi = acc[o][2] + acc[o][3];
                parts[(sgi*Out+o)*32+lane] = lo+hi;
            }
            if (G > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (int o=0; o<Out; ++o) {
                if (uint(o) % uint(G) != sgi) continue;
                float2 v[4] = {};
                #pragma clang loop unroll(full)
                for (int g=0; g<G; g++) v[g] = parts[(g*Out+o)*32+lane];
                const float2 sum = G == 4 ? (v[0]+v[1]) + (v[2]+v[3]) : G == 2 ? v[0]+v[1] : v[0];
                const uint row = (xi+uint(o)/Q)*8u+i, col = (wi+uint(o)%Q)*8u+j;
                *(device float2*)(partial + (row*uint(S) + slice)*uint(N) + col) = sum;
            }
            """
        /// `dotSource`'s loop between the two; nil when its marks are missing.
        static let source: String? = {
            let dot = Bank.dotSource
            guard let a = dot.range(of: "const uint i = ((lane/4)&4)+((lane/2)%4);"),
                let b = dot.range(of: "// First two stages of the original butterfly", range: a.upperBound ..< dot.endIndex)
            else { return nil }
            return head + String(dot[a.lowerBound ..< b.lowerBound]) + tail
        }()

        static func make(_ w: Int, bank: Bank, p: Int, q: Int, parts s: Int) -> WideLate? {
            guard let source, bank.k == 8192, bank.n == 256, w % (8 * p) == 0, 32 % q == 0, p * q <= 4,
                let rows = Qwen4ExpAccelQ8.lateRowsLaunch(w: w, parts: s)
            else { return nil }
            let g = 8 / s, tiles = (w / (8 * p)) * (32 / q)
            let kernel = MLXFast.metalKernel(
                name: "qwen4_hc_down_late", inputNames: ["x", "w", "params", "inject_w", "inject_s", "inject_b", "sums"],
                outputNames: ["combined", "partial"], source: source,
                header: "#include <metal_simdgroup_matrix>\n#define HC_DOWN_FRAGMENTS 1\n" + sumsDefine + wideLaneHeader, ensureRowContiguous: true)
            return WideLate(
                bank: bank, width: w, parts: s,
                down: kernel.prepare(
                    template: [("T", DType.bfloat16), ("W", w), ("K", 8192), ("N", 256), ("P", p), ("Q", q), ("S", s)],
                    grid: (32, ((w + 4 * g - 1) / (4 * g) + s * tiles) * g, 1), threadGroup: (32, g, 1),
                    outputShapes: [[1, w, 260], [w, s, 256]], outputDTypes: [.bfloat16, .float32]),
                rows: rows)
        }
    }

    // Interleaving the four streams in the weight table lets two adjacent
    // lanes finish the BF16 four-way mix without a second dispatch.
    struct WideUp {
        typealias Bank = Qwen4ExpWideWindow.MatrixBank
        let bank: Bank
        let width: Int
        let launch: MLXFast.MLXFastKernel.Launch

        func callAsFunction(_ a: [MLXArray]) -> [MLXArray]? {
            guard bank.stream == .default, a.count == 7,
                a[0].shape == [1, width, 260], a[0].dtype == .bfloat16,
                a[4].shape == [1, width, 8192], a[4].dtype == .bfloat16,
                a[5].shape == [1, width, 256], a[5].dtype == .bfloat16,
                a[6].shape == [width, 32], a[6].dtype == .float32,
                let key = Bank.key(a[1], a[2], a[3]), let table = bank.entries[key]
            else { return nil }
            return launch([a[0], table[0], table[1], a[4], a[5], a[6]])
        }

        func agrees(_ mixers: [Qwen4ExpGatedResidual], inputs: [MLXArray],
                    using scalar: MLXFast.MLXFastKernel.Launch) -> Bool {
            guard !inputs.isEmpty else { return false }
            let pass = try? withError { fault -> Bool in
                let probes = inputs.map { x -> [MLXArray] in
                    let a = contiguous(x[0..., 0..., 0 ..< 256])
                    let sums = MLX.sum(a.asType(.float32).reshaped(width, 32, 8), axis: 2)
                    return [contiguous(x[0..., 0..., 0 ..< 260]), x, a, sums]
                }
                for (i, m) in mixers.enumerated() {
                    guard let q = m.inputMixWeightUp as? QuantizedLinear, let b = q.biases
                    else { return false }
                    let p = probes[i % probes.count]
                    let a = [p[0], q.weight, q.scales, b, p[1], p[2], p[3]]
                    guard let next = self(a), next.count == 2 else { return false }
                    let old = scalar(a)
                    guard old.count == 2 else { return false }
                    let equal = old.indices.map { j in
                        arrayEqual(old[j].view(dtype: .uint16), next[j].view(dtype: .uint16))
                    }
                    try checkedEval(equal)
                    try fault.check()
                    if !equal.allSatisfy({ $0.item(Bool.self) }) { return false }
                }
                return true
            }
            return pass == true
        }

        static let kernel = makeKernel(expanded: false)
        static let expandedKernel = makeKernel(expanded: true)

        static func makeKernel(expanded: Bool) -> MLXFast.MLXFastKernel {
            MLXFast.metalKernel(
            name: expanded ? "qwen4_hc_up_bf16_codes" : "qwen4_hc_up_fragments",
            inputNames: ["combined", "w", "params", "normed", "act", "sums"],
            outputNames: ["mixed", "injection"], source: """
                constexpr uint K=256u, OUT=4u, TS=W/(8*P), HALF_GROUPS=8u/SG;
                static_assert(W%(8*P)==0 && P*Q==4, "tile");
                const uint lane=thread_index_in_simdgroup;
                const uint sid=simdgroup_index_in_threadgroup;
                const uint tid=threadgroup_position_in_grid.y;
                if (tid==0u) {
                    for (uint a=sid*32u+lane; a<W*4u; a+=32u*SG) {
                        const T v=combined[(a/4u)*260u+256u+a%4u];
                        injection[a]=T(2.0f)*hcu_sigmoid(v/T(4.0f));
                    }
                    return;
                }
                const uint job=tid-1u;
                const uint xi=(job%TS)*P, wi=(job/TS)*Q;
                const uint i=((lane/4)&4)+((lane/2)%4);
                const uint j=((lane/4)&2)*2+(lane%2)*2;
                using Mat=simdgroup_matrix<float,8,8>;
                // Each SIMD group processes either one or two consecutive half groups.
                float2 per[OUT][HALF_GROUPS];
                #pragma clang loop unroll(full)
                for (int z=0; z<HALF_GROUPS; z++) {
                    const uint halfGroup=sid*HALF_GROUPS+z;
                    uint4 aa[P];
                    float4 sm[P], coeff[Q];
                    #if defined(Q8_EXPANDED)
                    uint4 bb[Q];
                    #else
                    uint2 bb[Q];
                    #endif
                    _Pragma("clang loop unroll(full)")
                    for (int u=0; u<P; u++) {
                        const uint at=((xi+u)*8u+i)*K+halfGroup*32u;
                        _Pragma("clang loop unroll(full)")
                        for (uint r=0; r<4; r++) aa[u][r]=*(const device uint*)(act+at+r*8u+j);
                        sm[u]=*(const device float4*)(sums+at/8u);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int v=0; v<Q; v++) {
                        const uint b=(wi+v)*8u+halfGroup;
                        #if defined(Q8_EXPANDED)
                        bb[v]=*(const device uint4*)(w+(b*32u+lane)*4u);
                        #else
                        bb[v]=*(const device uint2*)(w+(b*32u+lane)*2u);
                        #endif
                        coeff[v]=float4(as_type<bfloat4>(*(const device uint2*)(params+(b/2u)*8u+j)));
                    }
                    float2 vals[OUT][4];
                    _Pragma("clang loop unroll(full)")
                    for (int r=0; r<4; r++) {
                        Mat A[P], B[Q];
                        _Pragma("clang loop unroll(full)")
                        for (int u=0; u<P; u++) {
                            const float2 ax=float2(as_type<bfloat2>(aa[u][r]));
                            A[u].thread_elements()[0]=ax.x;
                            A[u].thread_elements()[1]=ax.y;
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int v=0; v<Q; v++) {
                            #if defined(Q8_EXPANDED)
                            const float2 wx=float2(as_type<bfloat2>(bb[v][r]));
                            #else
                            const uint bits=(bb[v][r/2]>>((r%2)*8))&0x00ff00ffu;
                            const float2 wx=float2(as_type<half2>(bits|0x64006400u)-half(1024));
                            #endif
                            B[v].thread_elements()[0]=wx.x;
                            B[v].thread_elements()[1]=wx.y;
                        }
                        _Pragma("clang loop unroll(full)")
                        for (int u=0; u<P; u++) {
                            _Pragma("clang loop unroll(full)")
                            for (int v=0; v<Q; v++) {
                                Mat D;
                                simdgroup_multiply_accumulate(D,A[u],B[v],make_filled_simdgroup_matrix<float,8,8>(0.0f));
                                const float2 part=float2(D.thread_elements()[0],D.thread_elements()[1]);
                                vals[u*Q+v][r]=coeff[v].xz*part+sm[u][r]*coeff[v].yw;
                            }
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int v=0; v<OUT; v++) {
                        per[v][z]=(vals[v][0]+vals[v][1])+(vals[v][2]+vals[v][3]);
                    }
                }
                // Keep the same adjacent-pair reduction order in both layouts.
                threadgroup float2 partials[SG*OUT*32];
                #pragma clang loop unroll(full)
                for (uint v=0; v<OUT; v++) {
                    float2 pair=per[v][0];
                    if constexpr (SG==4) pair+=per[v][1];
                    partials[(sid*OUT+v)*32u+lane]=pair;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sid>=OUT) return;
                float2 v[SG];
                #pragma clang loop unroll(full)
                for (uint g=0; g<SG; g++) v[g]=partials[(g*OUT+sid)*32u+lane];
                float2 value=(v[0]+v[1])+(v[2]+v[3]);
                if constexpr (SG==8) value+=(v[4]+v[5])+(v[6]+v[7]);
                // Adjacent lanes own streams 0,1 and 2,3 for one column. Preserve
                // the BF16 sigmoid, the explicit positive zero and all three additions.
                const uint row=(xi+sid/Q)*8u+i, col=(wi+sid%Q)*2u+j/4u;
                const uint at=row*8192u+col+(j%4u)*2048u;
                const T a=hcu_sigmoid(T(value.x))*normed[at]+T(0);
                const T b=hcu_sigmoid(T(value.y))*normed[at+2048u]+T(0);
                const uint other=simd_shuffle_xor(as_type<uint>(bfloat2(a,b)),ushort(1));
                const bfloat2 peer=as_type<bfloat2>(other);
                if ((lane&1u)==0u) mixed[row*2048u+col]=(peer.y+(peer.x+(b+a)))*T(0.25f);
                """, header: "#include <metal_simdgroup_matrix>\n"
                    + (expanded ? "#define Q8_EXPANDED 1\n" : "") + upmixHeader,
                    ensureRowContiguous: true)
        }

        /// `small`: eight SIMD groups with one half group each (the extra `small_fragments`
        /// candidate); otherwise the original four with two each. Same reduction tree.
        static func make(_ w: Int, bank: Bank, small: Bool = false) -> WideUp? {
            guard bank.k == 256, bank.n == 8192, w >= 24, w <= 128, w % 8 == 0,
                !small || smallFragmentWidths.contains(w) else { return nil }
            let p = w % 16 == 0 ? 2 : 1
            let q = 4 / p
            let jobs = 1 + 8192 * w / (p * q * 64)
            let sg = small ? 8 : 4
            let launch = (bank.expanded ? expandedKernel : kernel).prepare(
                template: [("T", DType.bfloat16), ("W", w), ("P", p), ("Q", q), ("SG", sg)],
                grid: (32, sg * jobs, 1), threadGroup: (32, sg, 1),
                outputShapes: [[1, w, 2048], [1, w, 4]], outputDTypes: [.bfloat16, .bfloat16])
            return WideUp(bank: bank, width: w, launch: launch)
        }
    }

    struct WideSet {
        let proj: MLXFast.MLXFastKernel.Launch
        let up: MLXFast.MLXFastKernel.Launch
        let sums: Bool
        var down: WideDown? = nil
        var lift: WideUp? = nil
        var tiles: Qwen4ExpAccelUp.Plan? = nil  // before `lift`
        var late: WideLate? = nil  // with `tiles` only, before `down`
        var front: Qwen4ExpHCFront.Plan? = nil  // with `tiles` only, before `late`
        var lateOnly = false  // for the checks at load: no quiet way round `late` or `front`
        /// Fused norm + down (one launch, normed kept in threadgroup memory); nil: two launches.
        var fusedPlain: FusedNormDown? = nil
        var fusedResidual: FusedNormDown? = nil
    }

    nonisolated(unsafe) private static var wideHCSets: [Int: WideSet] = [:]
    /// `DARKBLOOM_QWEN4_HC_SMALL_FRAGMENTS=0` drops the extra `small_fragments` candidate; the
    /// original fragment candidates are built either way.
    static let smallFragmentsEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_SMALL_FRAGMENTS")
    static let smallFragmentWidths: Set<Int> = [24, 104, 128]
    /// `DARKBLOOM_QWEN4_HC_DOWN_TUNED=0` drops the extra `small_fragments_tuned` candidate: the
    /// small-tile set with its down launch rescheduled (output panels first at 104 rows, the K
    /// loop unrolled by two at 128). Same arithmetic in the same order.
    static let tunedDownEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_DOWN_TUNED")
    static let groupedPanelsEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_GROUPED_PANELS")
    /// Bit-exact sets that reorder the same small-tile work. Their load-race gaps (about 1 %)
    /// sit inside the sweep's noise, so the first of these that clears the cutoff and lands
    /// within 2 % of the fastest is served. `DARKBLOOM_QWEN4_HC_PREFER_GROUPED=0`: fastest only.
    static let preferredSets: [String] =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_PREFER_GROUPED")
            ? (expandedUpHybrid ? ["small_fragments_grouped_expanded"] : []) + ["small_fragments_grouped"] : []
    /// Off unless `DARKBLOOM_QWEN4_HC_EXP_UP_HYBRID=1`: builds the BF16 code copy of the up bank
    /// (two bytes per weight) and adds `<set>_expanded` for the tuned and grouped small sets at
    /// 104 and 128 rows, with the eight-group small up reading those codes. Same products and
    /// order; checked and raced like the other sets. The large-tile expanded set stays behind
    /// `DARKBLOOM_QWEN4_WIDE_Q8_EXPANDED=1`.
    static let expandedUpHybrid: Bool = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_EXP_UP_HYBRID"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(r ?? "")
    }()
    private static let wideSumsEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_WIDE_SUMS")
    private static let sumsDefine = "\n#define HC_WIDE_SUMS 1\n"
    private struct WideNormLaunchKey: Hashable {
        let tokens: Int
        let weight: DType
        let residual: Bool
        let sums: Bool
    }

    nonisolated(unsafe) private static var wideNormLaunches:
        [WideNormLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    /// Keep the plain and summed output contracts separate.
    private static func wideNormLaunch(tokens: Int, weight: DType, residual: Bool, sums: Bool)
        -> MLXFast.MLXFastKernel.Launch
    {
        let key = WideNormLaunchKey(tokens: tokens, weight: weight, residual: residual, sums: sums)
        return launchCacheLock.withLock {
            if let cached = wideNormLaunches[key] { return cached }
            let norm = sums ? normWithSums : normKernel
            let built = norm.prepare(
                template: [
                    ("T", DType.bfloat16), ("WT", weight), ("H", 2048), ("RESIDUAL", residual),
                ],
                grid: (512, 4, tokens), threadGroup: (512, 1, 1),
                outputShapes: [[1, tokens, 8192], [1, tokens, 8192]] + (sums ? [[tokens, 1024]] : []),
                outputDTypes: sums ? [.bfloat16, .bfloat16, .float32] : [.bfloat16, .bfloat16])
            if wideNormLaunches.count < launchCacheLimit { wideNormLaunches[key] = built }
            return built
        }
    }

    /// Load only: the residual `hyper + branch * injection` as `applyWide` makes it.
    static func wideInjected(hyper: MLXArray, branch: MLXArray, injection: MLXArray) -> MLXArray? {
        let w = hyper.dim(1), sums = launchCacheLock.withLock { wideHCSets[w]?.sums } ?? wideSumsEnabled
        let (inv, eps) = decodeConstants(hidden: 2048, eps: 1e-6, short: false)
        return wideNormLaunch(tokens: w, weight: .bfloat16, residual: true, sums: sums)(
            [hyper, branch, injection, MLXArray.zeros([8192], dtype: .bfloat16), eps, inv]).first
    }

    private static let normWithSums = MLXFast.metalKernel(
        name: "qwen4_hc_wide_norm_sums",
        inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv"],
        outputNames: ["hidden", "normed", "norm_sums"],
        source: normSource, header: sumsDefine, ensureRowContiguous: true)
    /// `DARKBLOOM_QWEN4_HC_NORMDOWN_FUSED=0`: keep the separate wide norm and down launches.
    static let fusedNormDownEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_NORMDOWN_FUSED")

    /// One launch for the wide mixer's norm and down projection: the normed
    /// streams stay in threadgroup memory for the projection, and the norm
    /// launch is not made at all. `hidden` and `normed` are still written for
    /// the residual and the up launch. Same arithmetic as `normSource` and the
    /// checked lane projection, bit for bit.
    struct FusedNormDown {
        let launch: MLXFast.MLXFastKernel.Launch
        let width: Int
        let sums: Bool
        let residual: Bool

        func callAsFunction(_ a: [MLXArray]) -> [MLXArray]? {
            guard a.count == 12 else { return nil }
            let y = launch(a)
            guard y.count == (sums ? 5 : 4) else { return nil }
            return y
        }
    }
    nonisolated(unsafe) private static var fusedNormDownCache: [String: FusedNormDown] = [:]

    private static let hcLaneHalveHeader = """
        template <int M, int STRIDE>
        struct HCLaneHalve {
          static __attribute__((always_inline)) inline float run(const thread float* v, uint lane) {
            const bool upper = (lane & uint(STRIDE)) != 0u;
            float next[M / 2];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < M / 2; ++i) {
              const float va = v[2 * i], vb = v[2 * i + 1];
              next[i] = select(va, vb, upper) + simd_shuffle_xor(select(vb, va, upper), ushort(STRIDE));
            }
            return HCLaneHalve<M / 2, 2 * STRIDE>::run(next, lane);
          }
        };
        template <int STRIDE>
        struct HCLaneHalve<1, STRIDE> {
          static __attribute__((always_inline)) inline float run(const thread float* v, uint) {
            float x = v[0];
            _Pragma("clang loop unroll(full)")
            for (int s = STRIDE; s < 32; s *= 2) x = x + simd_shuffle_xor(x, ushort(s));
            return x;
          }
        };
        """

    private static let fusedNormDownSource = """
        const uint tid = thread_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tg = threadgroup_position_in_grid.x;
        const uint block = tg >> 1u, hpart = tg & 1u;
        const uint t0 = block * 4u;
        const uint r0 = hpart * 128u + sg * 8u;
        threadgroup T nb[8192];
        threadgroup float shared[32];
        float acc[4][8];
        float injAcc[4][4];
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 4u; ++t) {
          #pragma clang loop unroll(full)
          for (uint r = 0; r < 8u; ++r) acc[t][r] = 0.0f;
          #pragma clang loop unroll(full)
          for (uint r = 0; r < 4u; ++r) injAcc[t][r] = 0.0f;
        }
        const bool isNorm = tid < 512u;
        #pragma clang loop unroll(disable)
        for (uint s = 0; s < 4u; ++s) {
          #pragma clang loop unroll(disable)
          for (uint t = 0; t < 4u; ++t) {
            const uint lid4 = tid * 4u;
            const uint tok = t0 + t;
            const uint gbase = tok * 8192u + s * 2048u + lid4;
            float xs[4];
            T gamma[4];
            if (isNorm) {
              #pragma clang loop unroll(full)
              for (uint i = 0; i < 4u; ++i) gamma[i] = weight[s * 2048u + lid4 + i];
              float total = 0.0f;
              #pragma clang loop unroll(full)
              for (uint i = 0; i < 4u; ++i) {
                T h;
                #if HC_ND_RESIDUAL
                {
                  T b = branch[tok * 2048u + lid4 + i];
                  T g = inject[tok * 4u + s];
                  T weighted = b * g;
                  h = hyper[gbase + i] + weighted;
                  if (hpart == 0u) hidden[gbase + i] = h;
                }
                #else
                h = hyper[gbase + i];
                #endif
                float y = static_cast<float>(h);
                xs[i] = y;
                float sq = y * y;
                total = sq + total;
              }
              float partial = simd_sum(total);
              if (lane == 0u) shared[sg] = partial;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (isNorm) {
              float value = (lane < 16u) ? shared[lane] : 0.0f;
              float sum = simd_sum(value);
              float mean = sum * inv[0];
              float shifted = mean + eps[0];
              float r = metal::precise::rsqrt(shifted);
              #pragma clang loop unroll(full)
              for (uint i = 0; i < 4u; ++i) {
                float scaled = xs[i] * r;
                float factor = 1.0f + static_cast<float>(gamma[i]);
                float out = scaled * factor;
                T tv = static_cast<T>(out);
                nb[t * 2048u + lid4 + i] = tv;
                if (hpart == 0u) normed[gbase + i] = tv;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
          if (sg < 16u) {
            #pragma clang loop unroll(disable)
            for (uint kk = 0; kk < 8u; ++kk) {
              const uint lcol = kk * 256u + lane * 8u;
              const uint col = s * 2048u + lcol;
              const uint grp = col >> 6u;
              const uint wi = col >> 2u;
              float a[4][8];
              float sm[4];
              #pragma clang loop unroll(full)
              for (uint t = 0; t < 4u; ++t) {
                float s8 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8u; ++j) {
                  float v = static_cast<float>(nb[t * 2048u + lcol + j]);
                  a[t][j] = v;
                  s8 += v;
                }
                sm[t] = s8;
              }
              #pragma clang loop unroll(full)
              for (uint r = 0; r < 8u; ++r) {
                const uint rr = r0 + r;
                const uint2 pw = *(const device uint2*)(down_w + rr * 2048u + wi);
                const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
                const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
                const float4 c0 = float4(ev.x, od.x, ev.y, od.y);
                const float4 c1 = float4(ev.z, od.z, ev.w, od.w);
                const float sc = static_cast<float>(down_s[rr * 128u + grp]);
                const float bi = static_cast<float>(down_b[rr * 128u + grp]);
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4u; ++t) {
                  float q = 0.0f;
                  q += a[t][0] * c0.x; q += a[t][1] * c0.y; q += a[t][2] * c0.z; q += a[t][3] * c0.w;
                  q += a[t][4] * c1.x; q += a[t][5] * c1.y; q += a[t][6] * c1.z; q += a[t][7] * c1.w;
                  acc[t][r] += sc * q + sm[t] * bi;
                }
              }
            }
          } else if (hpart == 0u) {
            #pragma clang loop unroll(disable)
            for (uint kk = 0; kk < 16u; ++kk) {
              const uint lcol = kk * 128u + lane * 4u;
              const uint col = s * 2048u + lcol;
              const uint grp = col >> 6u;
              const uint wi = col >> 2u;
              float a[4][4];
              float sm[4];
              #pragma clang loop unroll(full)
              for (uint t = 0; t < 4u; ++t) {
                float s4 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4u; ++j) {
                  float v = static_cast<float>(nb[t * 2048u + lcol + j]);
                  a[t][j] = v;
                  s4 += v;
                }
                sm[t] = s4;
              }
              #pragma clang loop unroll(full)
              for (uint r = 0; r < 4u; ++r) {
                const uint pw1 = inj_w[r * 2048u + wi];
                const half2 ev = as_type<half2>((pw1 & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                const half2 od = as_type<half2>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                const float4 c0 = float4(float(ev.x), float(od.x), float(ev.y), float(od.y));
                const float sc = static_cast<float>(inj_s[r * 128u + grp]);
                const float bi = static_cast<float>(inj_b[r * 128u + grp]);
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4u; ++t) {
                  float q = 0.0f;
                  q += a[t][0] * c0.x; q += a[t][1] * c0.y; q += a[t][2] * c0.z; q += a[t][3] * c0.w;
                  injAcc[t][r] += sc * q + sm[t] * bi;
                }
              }
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sg < 16u) {
          float flat[32];
          #pragma clang loop unroll(full)
          for (uint t = 0; t < 4u; ++t)
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 8u; ++r) flat[t * 8u + r] = acc[t][r];
          const T v = static_cast<T>(HCLaneHalve<32, 1>::run(flat, lane));
          const uint tok = t0 + lane / 8u, row = r0 + lane % 8u;
          combined[tok * 260u + row] = v;
          const T value = hca_activate(v);
          act[tok * 256u + row] = value;
          #if HC_ND_SUMS
          float part = 0.0f;
          #pragma clang loop unroll(full)
          for (uint j = 0; j < 8u; ++j) part += simd_shuffle(float(value), ushort((lane & 24u) + j));
          if ((lane & 7u) == 0u) act_sums[tok * 32u + row / 8u] = part;
          #endif
        } else if (hpart == 0u) {
          float flat[16];
          #pragma clang loop unroll(full)
          for (uint t = 0; t < 4u; ++t)
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4u; ++r) flat[t * 4u + r] = injAcc[t][r];
          const T v = static_cast<T>(HCLaneHalve<16, 1>::run(flat, lane));
          if (lane < 16u) {
            const uint tok = t0 + lane / 4u, row = lane % 4u;
            combined[tok * 260u + 256u + row] = v;
          }
        }
        """

    private static func fusedNormDown(width w: Int, sums: Bool, residual: Bool) -> FusedNormDown? {
        guard fusedNormDownEnabled, w == 104 || w == 128, Device.defaultDevice().deviceType == .gpu else { return nil }
        let key = "\(w)-\(sums)-\(residual)"
        return launchCacheLock.withLock {
            if let cached = fusedNormDownCache[key] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_hc_wide_norm_down_\(w)_\(sums ? 1 : 0)_\(residual ? 1 : 0)",
                inputNames: ["hyper", "branch", "inject", "weight", "eps", "inv",
                    "down_w", "down_s", "down_b", "inj_w", "inj_s", "inj_b"],
                outputNames: ["hidden", "normed", "combined", "act"] + (sums ? ["act_sums"] : []),
                source: fusedNormDownSource,
                header: "#define HC_ND_SUMS \(sums ? 1 : 0)\n#define HC_ND_RESIDUAL \(residual ? 1 : 0)\n"
                    + "using namespace metal;\n" + qwen4HCActHeader + hcLaneHalveHeader,
                ensureRowContiguous: true)
            let built = kernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (544 * (w / 4 * 2), 1, 1), threadGroup: (544, 1, 1),
                outputShapes: [[1, w, 8192], [1, w, 8192], [1, w, 260], [1, w, 256]] + (sums ? [[w, 32]] : []),
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .bfloat16] + (sums ? [.float32] : []))
            let fused = FusedNormDown(launch: built, width: w, sums: sums, residual: residual)
            if fusedNormDownCache.count < launchCacheLimit { fusedNormDownCache[key] = fused }
            return fused
        }
    }

    static let wideHCSplit: Bool = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_HC_SPLIT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "off", "false"].contains(r ?? "")
    }()
    private static let wideProjHeader = qwen4HCActHeader + windowPairProjectionHeader + """
template <typename T, int N, int R, int W>
inline void hc_wide_project(
 const device T* x, const device uint* wt, const device T* sc, const device T* bi,
 device T* combined, device T* act, threadgroup float* partial, uint row0, uint sg, uint lane) {
 constexpr int PBLOCKS = (8192 / (32 * N)) / 4, STEP = PBLOCKS / 8, OWN = R, CH = W / 8;
 float acc[CH][OWN];
 for (int ch = 0; ch < CH; ++ch) for (int o = 0; o < OWN; ++o) acc[ch][o] = 0.0f;
 #pragma clang loop unroll(disable)
 for (int p = 0; p < 4; ++p) {
  half4 qa[STEP][R][N / 4]; float sa[STEP][R], ba[STEP][R];
  _Pragma("clang loop unroll(full)")
  for (int u = 0; u < STEP; ++u)
   hc_pair_load<T, N, R>(wt, sc, bi, row0, ((uint(p * PBLOCKS) + sg * uint(STEP) + uint(u)) * 32u + lane) * uint(N), qa[u], sa[u], ba[u]);
  _Pragma("clang loop unroll(full)")
  for (int ch = 0; ch < CH; ++ch) {
   if (p > 0 || ch > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
   _Pragma("clang loop unroll(full)")
   for (int u = 0; u < STEP; ++u) {
    const uint lb = sg * uint(STEP) + uint(u), col = ((uint(p * PBLOCKS) + lb) * 32u + lane) * uint(N);
    #pragma clang loop unroll(full)
    for (int t = 0; t < 8; ++t) {
     const device packed_ushort4* a = (const device packed_ushort4*)(x + uint(ch * 8 + t) * 8192u + col);
     float4 xv[N / 4]; float sum = 0.0f;
     _Pragma("clang loop unroll(full)")
     for (int j = 0; j < N / 4; ++j) { xv[j] = float4(as_type<vec<T, 4>>(ushort4(a[j]))); for (int k = 0; k < 4; ++k) sum += xv[j][k]; }
     _Pragma("clang loop unroll(full)")
     for (int r = 0; r < R; ++r) {
      float dot = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (int j = 0; j < N / 4; ++j) for (int k = 0; k < 4; ++k) dot += xv[j][k] * float(qa[u][r][j][k]);
      partial[(uint(t * R + r) * uint(PBLOCKS) + lb) * 32u + lane] = sa[u][r] * dot + sum * ba[u][r];
     }
    }
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for (int o = 0; o < OWN; ++o) {
    const uint oi = uint(o * 8) + sg;
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < PBLOCKS; ++i) acc[ch][o] += partial[(oi * uint(PBLOCKS) + uint(i)) * 32u + lane];
   }
  }
 }
 for (int ch = 0; ch < CH; ++ch) for (int o = 0; o < OWN; ++o) {
  const float red = simd_sum(acc[ch][o]);
  if (lane == 0u) {
   const uint oi = uint(o * 8) + sg, tok = uint(ch * 8) + oi / uint(R), row = row0 + oi % uint(R);
   const T v = T(red);
   combined[tok * 260u + (N == 8 ? 0u : 256u) + row] = v;
   if (N == 8) act[tok * 256u + row] = hca_activate(v);
  }
 }
}
"""
    private static func wideProjSource(width w: Int) -> String {
        """
const uint tg = threadgroup_position_in_grid.y, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
threadgroup float partial[16 * 8 * 32];
if (tg < 4u) hc_wide_project<T, 4, 1, \(w)>(x, inject_w, inject_s, inject_b, combined, act, partial, tg, sg, lane);
else hc_wide_project<T, 8, 2, \(w)>(x, down_w, down_s, down_b, combined, act, partial, 2u * (tg - 4u), sg, lane);
"""
    }
    private static func wideUpSource(width w: Int) -> String {
        """
constexpr int W = \(w);
const uint tg = threadgroup_position_in_grid.y, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
if (tg == 512u) {
 if (sg == 0u) for (uint l = lane; l < uint(W * 4); l += 32u) injection[l] = T(2.0f) * hcu_sigmoid(combined[(l / 4u) * 260u + 256u + (l % 4u)] / T(4.0f));
 return;
}
const uint column = tg * 4u + sg, lt = (lane / 4u) % 4u, ls = lane % 4u;
half4 lo[4], hi[4]; float scale[4], bias[4];
_Pragma("clang loop unroll(full)")
for (int s = 0; s < 4; ++s) {
 const uint row = column + uint(s) * 2048u;
 const uint2 ws = uint2(*(const device packed_uint2*)(w + row * 64u + lane * 2u));
 const half4 ev = as_type<half4>((ws & 0x00ff00ffu) | 0x64006400u) - half(1024);
 const half4 od = as_type<half4>(((ws >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
 lo[s] = half4(ev.x, od.x, ev.y, od.y); hi[s] = half4(ev.z, od.z, ev.w, od.w);
 scale[s] = float(scales[row * 4u + lane / 8u]); bias[s] = float(biases[row * 4u + lane / 8u]);
}
#pragma clang loop unroll(disable)
for (int h = 0; h < W / 4; ++h) {
 const device T* act_p = act + uint(h * 4) * 256u;
 device T* mixed_p = mixed + uint(h * 4) * 2048u;
 T stream_v = lane < 16u ? normed[(uint(h * 4) + lt) * 8192u + column + ls * 2048u] : T(0);
 float v[16];
 #pragma clang loop unroll(full)
 for (int t = 0; t < 4; ++t) {
#ifdef HC_WIDE_COLUMNS
  // The projection writes 256 contiguous BF16 values per token.
  const uint4 a = *(const device uint4*)(act_p + uint(t) * 256u + lane * 8u);
  const float4 a0 = float4(as_type<vec<T, 4>>(a.xy)), a1 = float4(as_type<vec<T, 4>>(a.zw));
#else
  const device packed_ushort4* a = (const device packed_ushort4*)(act_p + uint(t) * 256u + lane * 8u);
  const float4 a0 = float4(as_type<vec<T, 4>>(ushort4(a[0]))), a1 = float4(as_type<vec<T, 4>>(ushort4(a[1])));
#endif
#ifdef HC_WIDE_SUMS
  const float sum = act_sums[(uint(h * 8) + uint(t)) * 32u + lane];
#else
  float sum = 0.0f;
  for (int i = 0; i < 4; ++i) sum += a0[i];
  for (int i = 0; i < 4; ++i) sum += a1[i];
#endif
  _Pragma("clang loop unroll(full)")
  for (int s = 0; s < 4; ++s) {
   float acc = 0.0f;
   for (int i = 0; i < 4; ++i) acc += a0[i] * float(lo[s][i]);
   for (int i = 0; i < 4; ++i) acc += a1[i] * float(hi[s][i]);
   v[t * 4 + s] = scale[s] * acc + sum * bias[s];
  }
 }
 \(pairUpmixReduce)
 const T lifted = (hcu_sigmoid(up) * stream_v) + T(0);
 const float l1 = quad_broadcast(float(lifted), ushort(1)), l2 = quad_broadcast(float(lifted), ushort(2)), l3 = quad_broadcast(float(lifted), ushort(3));
 if (ls == 0u && lane < 16u) mixed_p[lt * 2048u + column] = (((T(l3) + (T(l2) + (T(l1) + lifted))))) * T(0.25f);
}
"""
    }
    // Same per-output statements with the serial token loops spread over threadgroups: the projection
    // runs one 8-token chunk per threadgroup (W/8 times the threadgroups) and the up mix runs two of
    // the W/4 four-token groups per grid z slice (W/8 slices). Each output value's arithmetic and order
    // are unchanged; the shorter per-threadgroup chains cut the latency of a dependent mixer chain.
    private static func wideProjSplitSource(width w: Int) -> String {
        """
const uint tg0 = threadgroup_position_in_grid.y, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint ch = tg0 / 132u, tg = tg0 % 132u;
threadgroup float partial[16 * 8 * 32];
const device T* xc = x + ch * 8u * 8192u; device T* cc = combined + ch * 8u * 260u; device T* ac = act + ch * 8u * 256u;
if (tg < 4u) hc_wide_project<T, 4, 1, 8>(xc, inject_w, inject_s, inject_b, cc, ac, partial, tg, sg, lane);
else hc_wide_project<T, 8, 2, 8>(xc, down_w, down_s, down_b, cc, ac, partial, 2u * (tg - 4u), sg, lane);
"""
    }
    /// The projection with one SIMD group for each four rows and four tokens: every lane reads
    /// its own columns, so there is no threadgroup memory and no barrier. The block sums, their
    /// order and the closing lane sum are those of `hc_wide_project`.
    private static let wideLanesEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_WIDE_LANES")
    private static let wideLaneHeader = qwen4HCActHeader + """
template <int M, int STRIDE>
struct HCLaneHalve {
  static __attribute__((always_inline)) inline float run(const thread float* v, uint lane) {
    const bool upper = (lane & uint(STRIDE)) != 0u;
    float next[M / 2];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < M / 2; ++i) {
      const float va = v[2 * i], vb = v[2 * i + 1];
      next[i] = select(va, vb, upper) + simd_shuffle_xor(select(vb, va, upper), ushort(STRIDE));
    }
    return HCLaneHalve<M / 2, 2 * STRIDE>::run(next, lane);
  }
};
template <int STRIDE>
struct HCLaneHalve<1, STRIDE> {
  static __attribute__((always_inline)) inline float run(const thread float* v, uint) {
    float x = v[0];
    _Pragma("clang loop unroll(full)")
    for (int s = STRIDE; s < 32; s *= 2) x = x + simd_shuffle_xor(x, ushort(s));
    return x;
  }
};
// One SIMD group: R mixer rows for TPG tokens, every lane N columns of each 32*N block.
template <typename T, int N, int OUT, int R, int TPG>
static __attribute__((always_inline)) inline void hc_lane_project(
    const device T* x, const device uint* w, const device T* scales, const device T* biases,
    device T* combined, device T* act,
#ifdef HC_WIDE_SUMS
    const device float* norm_sums, device float* act_sums,
#endif
    uint r0, uint t0, uint lane) {
  float acc[TPG][R] = {};
  #pragma clang loop unroll(disable)
  for (uint k = 0u; k < 8192u; k += 32u * uint(N)) {
    const uint col = k + lane * uint(N), grp = col >> 6u, wi = col >> 2u;
    float4 a[TPG][N / 4]; float sm[TPG];
    _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
      float s = 0.0f;
#ifdef HC_WIDE_COLUMNS
      // The summed projection consumes whole eight-element blocks of the
      // contiguous normalized tensor. Each starts on a 16-byte boundary.
      const device T* xp = x + (t0 + uint(t)) * 8192u + col;
      if (N == 8) {
        const uint4 bits = *(const device uint4*)xp;
        a[t][0] = float4(as_type<vec<T, 4>>(bits.xy));
        a[t][N / 4 - 1] = float4(as_type<vec<T, 4>>(bits.zw));
      } else {
        a[t][0] = float4(*(const device vec<T, 4>*)xp);
      }
#else
      const device packed_ushort4* p = (const device packed_ushort4*)(x + (t0 + uint(t)) * 8192u + col);
#endif
      _Pragma("clang loop unroll(full)") for (int j = 0; j < N / 4; ++j) {
#ifndef HC_WIDE_COLUMNS
        a[t][j] = float4(as_type<vec<T, 4>>(ushort4(p[j])));
#endif
#ifdef HC_WIDE_SUMS
        if (N == 4)
#endif
        for (int i = 0; i < 4; ++i) s += a[t][j][i];
      }
#ifdef HC_WIDE_SUMS
      sm[t] = N == 8 ? norm_sums[(t0 + uint(t)) * 1024u + col / 8u] : s;
#else
      sm[t] = s;
#endif
    }
    _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) {
      const uint rr = r0 + uint(r);
      float4 c[N / 4];
      if (N == 8) {
        const uint2 pw = uint2(*(const device packed_uint2*)(w + rr * 2048u + wi));
        const half4 ev = as_type<half4>((pw & 0x00ff00ffu) | 0x64006400u) - half(1024);
        const half4 od = as_type<half4>(((pw >> 8u) & 0x00ff00ffu) | 0x64006400u) - half(1024);
        c[0] = float4(ev.x, od.x, ev.y, od.y); c[N / 4 - 1] = float4(ev.z, od.z, ev.w, od.w);
      } else {
        const uint pw1 = w[rr * 2048u + wi];
        const half2 ev = as_type<half2>((pw1 & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
        const half2 od = as_type<half2>(((pw1 >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
        c[0] = float4(float(ev.x), float(od.x), float(ev.y), float(od.y));
      }
      const float sc = float(scales[rr * 128u + grp]), bi = float(biases[rr * 128u + grp]);
      _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t) {
        float q = 0.0f;
        _Pragma("clang loop unroll(full)") for (int j = 0; j < N / 4; ++j)
          for (int i = 0; i < 4; ++i) q += a[t][j][i] * float(c[j][i]);
        acc[t][r] += sc * q + sm[t] * bi;
      }
    }
  }
  float flat[TPG * R];
  _Pragma("clang loop unroll(full)") for (int t = 0; t < TPG; ++t)
    _Pragma("clang loop unroll(full)") for (int r = 0; r < R; ++r) flat[t * R + r] = acc[t][r];
  const T v = T(HCLaneHalve<TPG * R, 1>::run(flat, lane));
  if (lane < uint(TPG * R)) {
    const uint tok = t0 + lane / uint(R), row = r0 + lane % uint(R);
    combined[tok * 260u + uint(OUT) + row] = v;
    if (N == 8) {
      const T value = hca_activate(v);
      act[tok * 256u + row] = value;
#ifdef HC_WIDE_SUMS
      // R is eight here. All 32 lanes contribute to four token sums.
      float part = 0.0f;
      _Pragma("clang loop unroll(full)")
      for (uint j = 0; j < 8; ++j)
        part += simd_shuffle(float(value), ushort((lane & 24u) + j));
      if ((lane & 7u) == 0u) act_sums[tok * 32u + row / 8u] = part;
#endif
    }
  }
}
"""
    // Visit the entire mixer for one quartet first. Longer windows can
    // cover eight output rows, leaving one result with every SIMD lane.
    private static func wideLaneSource(width w: Int, sums: Bool = false, columns: Bool = false) -> String {
        let r = w <= 32 && !sums ? 4 : 8
        let args = sums ? "norm_sums, act_sums, " : ""
        // Send consecutive groups over the token tiles of a single
        // eight-row weight block before advancing to the next block.
        let group = columns
            ? "threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup"
            : "threadgroup_position_in_grid.y"
        let origin = columns
            ? "(d / \(w / 4)u) * \(r)u, (d % \(w / 4)u) * 4u"
            : "(d % \(256 / r)u) * \(r)u, (d / \(256 / r)u) * 4u"
        return """
const uint g = \(group), lane = thread_index_in_simdgroup;
if (g < \(w / 4)u) hc_lane_project<T, 4, 256, 4, 4>(x, inject_w, inject_s, inject_b, combined, act, \(args)0u, g * 4u, lane);
else {
 const uint d = g - \(w / 4)u;
 hc_lane_project<T, 8, 0, \(r), 4>(x, down_w, down_s, down_b, combined, act,
    \(args)\(origin), lane);
}
"""
    }
    private static func wideUpSplitSource(
        width w: Int, singleRead: Bool = false, quarters: Bool = false
    ) -> String? {
        let src = wideUpSource(width: w)
        let a1 = "for (int h = 0; h < W / 4; ++h) {", a2 = " if (sg == 0u) for (uint l = lane;"
        guard src.components(separatedBy: a1).count == 2, src.components(separatedBy: a2).count == 2, w % 8 == 0 else { return nil }
        // Each group in a 128-row quarter consumes four successive octets.
        // Keep the ordinary 16 slices available on the same device.
        guard !quarters || (w == 128 && !singleRead) else { return nil }
        let hpz = quarters ? 4 : (w == 96 ? 3 : 1)
        let parts = w / (8 * hpz)
        // All 32 lanes own a token/stream pair. The four streams in a quad
        // still produce one channel in the same order.
        guard Qwen4ExpLaneSums.on("quad"), src.contains("qwen4_lane_sum<16>") else { return nil }
        let octet = src
            .replacingOccurrences(of: "lane < 16u", with: "lane < 32u")
            .replacingOccurrences(of: "lt = (lane / 4u) % 4u", with: "lt = lane / 4u")
            .replacingOccurrences(of: "uint(h * 4)", with: "uint(h * 8)")
            .replacingOccurrences(of: "float v[16]", with: "float v[32]")
            .replacingOccurrences(of: "t < 4;", with: "t < 8;")
            .replacingOccurrences(of: "qwen4_lane_sum<16>", with: "qwen4_lane_sum<32>")
        // In a single pass a SIMD group unpacks four weight rows once
        // and streams every eight-token tile past them. Keep the split
        // alternative in the race for GPUs that need the extra groups.
        if singleRead {
            return octet
                .replacingOccurrences(of: a1, with: "for (int h = 0; h < W / 8; ++h) {")
                .replacingOccurrences(of: "tg == 512u", with: "tg == 128u")
                .replacingOccurrences(of: "column = tg * 4u + sg", with: "column = tg * 16u + sg")
        }
        let chunk = octet.replacingOccurrences(of: a1, with: "for (int h = int(threadgroup_position_in_grid.z) * \(hpz); h < int(threadgroup_position_in_grid.z + 1u) * \(hpz); ++h) {")
            .replacingOccurrences(of: a2, with: " if (sg == 0u && threadgroup_position_in_grid.z == 0u) for (uint l = lane;")
            .replacingOccurrences(of: "tg == 512u", with: "tg == 128u")
            .replacingOccurrences(of: "column = tg * 4u + sg", with: "column = tg * 16u + sg")
        // Consecutive groups reuse the same columns on each token chunk.
        guard quarters || w <= 32 || w == 96 else { return chunk }
        return chunk
            .replacingOccurrences(of: "threadgroup_position_in_grid.z",
                with: "(threadgroup_position_in_grid.y % \(parts)u)")
            .replacingOccurrences(of: "tg = threadgroup_position_in_grid.y,",
                with: "tg = threadgroup_position_in_grid.y / \(parts)u,")
    }
    static func applyWide(
        _ mixer: Qwen4ExpGatedResidual, hyper: MLXArray, pending: (branch: MLXArray, inject: MLXArray)?,
        using override: WideSet? = nil,
        injection: QuantizedLinear? = nil
    ) -> (MLXArray, MLXArray, MLXArray)? {
        let w = hyper.ndim == 3 ? hyper.dim(1) : 0
        // Wider windows without a set of their own: the checked 32-row set on each
        // 32-row slice (rows are independent).
        if w > 32, w % 32 == 0, override == nil, hyper.dim(0) == 1,
            launchCacheLock.withLock({ wideHCSets[32] != nil && wideHCSets[w] == nil })
        {
            var parts = [(MLXArray, MLXArray, MLXArray)]()
            for s in stride(from: 0, to: w, by: 32) {
                let r = s ..< (s + 32)
                guard let p = applyWide(
                    mixer, hyper: hyper[0..., r, 0...],
                    pending: pending.map { (branch: $0.branch[0..., r, 0...], inject: $0.inject[0..., r, 0...]) },
                    injection: injection)
                else { return nil }
                parts.append(p)
            }
            return (concatenated(parts.map(\.0), axis: 1), concatenated(parts.map(\.1), axis: 1),
                    concatenated(parts.map(\.2), axis: 1))
        }
        guard w >= 24, w % 8 == 0, hyper.dim(0) == 1, hyper.dtype == .bfloat16,
            let set = override ?? launchCacheLock.withLock({ wideHCSets[w] }),
            let plan = mixer.fusedPlan(hyper[0..., 0 ..< 4, 0...], injection: injection), plan.hidden == 2048, plan.hcCount == 4,
            plan.rows == 256, plan.up.bits == 8, plan.up.groupSize == 64, let ub = plan.up.biases,
            let injW = injection ?? (mixer.blockInjectWeight as? QuantizedLinear), let downW = mixer.inputMixWeightDown as? QuantizedLinear,
            downW.bits == 8, downW.groupSize == 64, injW.bits == 8, injW.groupSize == 64,
            let db = downW.biases, let ib = injW.biases
        else { return nil }
        let res = pending != nil
        let (inv, eps) = decodeConstants(hidden: 2048, eps: mixer.hcNorm.eps, short: false)
        if let fused = res ? set.fusedResidual : set.fusedPlain {
            let a = [hyper, pending?.branch ?? hyper, pending?.inject ?? hyper,
                     mixer.hcNorm.weight, eps, inv,
                     downW.weight, downW.scales, db, injW.weight, injW.scales, ib]
            if let y = fused(a) {
                var up = [y[2], plan.up.weight, plan.up.scales, ub, y[1], y[3]]
                if set.sums { up.append(y[4]) }
                let u = set.tiles?(up) ?? set.lift?(up) ?? set.up(up)
                if u.count == 2 { return (res ? y[0] : hyper, u[0], u[1]) }
            }
        }
        if let front = set.front, let tiles = set.tiles,
            let f = front(
                [hyper, pending?.branch ?? hyper, pending?.inject ?? hyper, mixer.hcNorm.weight, eps, inv], residual: res,
                down: [downW.weight, downW.scales, db], injection: [injW.weight, injW.scales, ib]),
            let u = tiles.late([f.combined, plan.up.weight, plan.up.scales, ub, f.normed], rows: f.rows)
        {
            return (res ? f.hidden : hyper, u[0], u[1])
        }
        if set.lateOnly, set.front != nil { return nil }
        let norm = wideNormLaunch(
            tokens: w, weight: mixer.hcNorm.weight.dtype, residual: res, sums: set.sums)
        let n = norm([
            hyper, pending?.branch ?? hyper, pending?.inject ?? hyper, mixer.hcNorm.weight, eps, inv,
        ])
        let expected = set.sums ? 3 : 2
        guard n.count == expected else { return nil }
        var down = [n[1], downW.weight, downW.scales, db, injW.weight, injW.scales, ib]
        if set.sums { down.append(n[2]) }
        if let late = set.late, let tiles = set.tiles, let d = late(down),
            let u = tiles.late([d.combined, plan.up.weight, plan.up.scales, ub, n[1]], rows: d.rows)
        {
            return (res ? n[0] : hyper, u[0], u[1])
        }
        if set.lateOnly { return nil }
        let p = set.down?(down) ?? set.proj(down)
        guard p.count == expected else { return nil }
        var up = [p[0], plan.up.weight, plan.up.scales, ub, n[1], p[1]]
        if set.sums { up.append(p[2]) }
        let u = set.tiles?(up) ?? set.lift?(up) ?? set.up(up)
        guard u.count == 2 else { return nil }
        return (res ? n[0] : hyper, u[0], u[1])
    }
    // The lane projection has both eight output rows and a full warp.
    // Share the input sums with the next stage without another dispatch.
    private static func wideSummedSet(
        _ w: Int, upSplit: String, singleRead: Bool = false, quarters: Bool = false
    ) -> WideSet {
        let defines = sumsDefine + (singleRead ? "#define HC_WIDE_COLUMNS\n" : "")
        let pk = MLXFast.metalKernel(
            name: "qwen4_hc_wide_proj_sums_\(w)" + (singleRead ? "_columns" : ""),
            inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b", "norm_sums"],
            outputNames: ["combined", "act", "act_sums"],
            source: wideLaneSource(width: w, sums: true, columns: singleRead),
            header: defines + wideLaneHeader,
            ensureRowContiguous: true)
        let uk = MLXFast.metalKernel(
            name: "qwen4_hc_wide_up_sums_\(w)" + (singleRead ? "_single" : (quarters ? "_quarters" : "")),
            inputNames: ["combined", "w", "scales", "biases", "normed", "act", "act_sums"],
            outputNames: ["mixed", "injection"], source: upSplit,
            header: defines + upmixHeader + Qwen4ExpLaneSums.header, ensureRowContiguous: true)
        let linear = quarters || w <= 32 || w == 96
        let groups = singleRead ? 1 : (quarters || w == 96 ? 4 : w / 8)
        let proj = pk.prepare(
            template: [("T", DType.bfloat16)], grid: (32, (w / 4) * 33, 1),
            threadGroup: (32, singleRead ? 2 : 1, 1),
            outputShapes: [[1, w, 260], [1, w, 256], [w, 32]], outputDTypes: [.bfloat16, .bfloat16, .float32])
        let up = uk.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 16 * 129 * (linear ? groups : 1), linear ? 1 : groups),
            threadGroup: (32, 16, 1),
            outputShapes: [[1, w, 2048], [1, w, 4]], outputDTypes: [.bfloat16, .bfloat16])
        return WideSet(proj: proj, up: up, sums: true)
    }

    private static func packable(_ q: QuantizedLinear, scales shape: [Int]) -> Bool {
        guard let biases = q.biases else { return false }
        guard q.weight.dtype == .uint32 else { return false }
        guard q.scales.shape == shape, q.scales.dtype == .bfloat16 else { return false }
        return biases.shape == shape && biases.dtype == .bfloat16
    }

    /// The final mixer when its two projections have the layer mixers' shapes, for
    /// their fragment tables: it runs the launches selected for them.
    /// `DARKBLOOM_QWEN4_FINAL_HC_FRAGMENTS=0` leaves it out, so it misses them.
    private static func finalMixerBank(_ mixer: Qwen4ExpGatedResidual?) -> [Qwen4ExpGatedResidual] {
        guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FINAL_HC_FRAGMENTS"), let mixer,
            let down = mixer.inputMixWeightDown as? QuantizedLinear,
            let up = mixer.inputMixWeightUp as? QuantizedLinear,
            down.bits == 8, up.bits == 8, down.groupSize == 64, up.groupSize == 64,
            down.mode == .affine, up.mode == .affine, down.bias == nil, up.bias == nil,
            down.weight.shape == [256, 2048], up.weight.shape == [8192, 64],
            // One bank that cannot be packed would cost every mixer its table.
            packable(down, scales: [256, 128]), packable(up, scales: [8192, 4])
        else { return [] }
        return [mixer]
    }

    /// `normSource` up to its octet sums, for `Qwen4ExpHCFront`; nil when the mark is missing.
    static let frontNormSource: String? = {
        let parts = normSource.components(separatedBy: "#ifdef HC_WIDE_SUMS\n// Two adjacent lanes")
        return parts.count == 2 ? parts[0] : nil
    }()
    /// `hc_lane_project`, its loop unrolled by four.
    static let frontLaneHeader = wideLaneHeader.replacingOccurrences(of: "unroll(disable)", with: "unroll_count(4)")

    /// Load only: `front` on every mixer against the launches of `set` and the rows pass of the up projection, bit for bit, on every input,
    /// with and without a pending branch in turn. nil, or what went wrong.
    private static func frontFault(
        _ front: Qwen4ExpHCFront.Plan, _ set: WideSet, mixers: [Qwen4ExpGatedResidual], inputs: [MLXArray], branch: MLXArray, inject: MLXArray
    ) -> String? {
        let w = front.width
        guard let rows = Qwen4ExpAccelQ8.singleRowsLaunch(w: w, k: 256), !inputs.isEmpty,
            let sample = mixers.lazy.compactMap({ $0.blockInjectWeight as? QuantizedLinear }).first
        else { return "nothing to compare with" }
        var fault = "a launch failed"
        let same = try? withError { error -> Bool in
            guard try front.placed() else { fault = "the product places its results otherwise"; return false }
            for (i, m) in mixers.enumerated() {
                let side = m.blockInjectWeight as? QuantizedLinear ?? sample
                guard let q = m.inputMixWeightDown as? QuantizedLinear, let b = q.biases, let sb = side.biases else { return false }
                let (inv, eps) = decodeConstants(hidden: 2048, eps: m.hcNorm.eps, short: false)
                let bank = [q.weight, q.scales, b], injection = [side.weight, side.scales, sb]
                var equal = [MLXArray]()
                for (j, x) in inputs.enumerated() {
                    let residual = (i + j) % 2 == 0
                    let a = [x, residual ? branch : x, residual ? inject : x, m.hcNorm.weight, eps, inv]
                    let n = wideNormLaunch(tokens: w, weight: m.hcNorm.weight.dtype, residual: residual, sums: set.sums)(a)
                    guard n.count == (set.sums ? 3 : 2) else { return false }
                    let args = [n[1]] + bank + injection + (set.sums ? [n[2]] : [])
                    let old = set.down?(args) ?? set.proj(args)
                    guard old.count == n.count, let f = front(a, residual: residual, down: bank, injection: injection), f.rows.count == 4
                    else { return false }
                    let up = rows([old[1]])
                    guard up.count == 4 else { return false }
                    var pairs: [(MLXArray, MLXArray, DType)] = [
                        (n[1], f.normed, .uint16), (old[1], f.rows[0], .uint16), (up[1], f.rows[1], .uint32), (up[2], f.rows[2], .uint16),
                        (up[3], f.rows[3], .uint32), (old[0][0..., 0..., 256 ..< 260], f.combined[0..., 0..., 256 ..< 260], .uint16),
                    ]
                    if residual { pairs.append((n[0], f.hidden, .uint16)) }
                    equal.append(stacked(pairs.map { arrayEqual($0.0.view(dtype: $0.2), $0.1.view(dtype: $0.2)) }).all())
                }
                try checkedEval(equal)
                try error.check()
                if let j = equal.firstIndex(where: { !$0.item(Bool.self) }) { fault = "mixer \(i) input \(j) differs"; return false }
            }
            return true
        }
        return same == true ? nil : fault
    }

    /// `DARKBLOOM_QWEN4_WIDE_HC_CHAINED=0`: the down launch stays with the set that won the race of whole sets.
    static let wideHCChained = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_HC_CHAINED")

    /// Load only: microseconds a mixer for each set, the mean of the 4 fastest of 16 samples (from `f205f1dc`, bellum19). The GPU runs a sample at one of two speeds about
    /// a fifth apart, whatever the set, and stays with one for a while: a median compares speeds and not sets. The order is alternated and
    /// starts at another set each time, so that no set keeps its neighbours. A sample is one evaluation of all mixers, each waiting for the one before (its input plus zero times one of that one's outputs), as a round runs them (after bdf51c17).
    private static func chainedTimes(
        _ sets: [WideSet], mixers: [Qwen4ExpGatedResidual], inputs: [(MLXArray, MLXArray, MLXArray)]
    ) -> [Double]? {
        guard sets.count > 1, !mixers.isEmpty, !inputs.isEmpty else { return nil }
        let zero = MLXArray(Float(0)).asType(.bfloat16)
        func sample(_ set: WideSet) throws -> Double {
            var keep = [MLXArray](), last: MLXArray?
            for (i, m) in mixers.enumerated() {
                let x = inputs[i % inputs.count]
                guard let y = applyWide(m, hyper: last.map { x.0 + $0 * zero } ?? x.0, pending: (x.1, x.2), using: set) else { return .infinity }
                keep += [y.0, y.1, y.2]
                last = y.1[0..., 0 ..< 1, 0 ..< 1]
            }
            let start = DispatchTime.now().uptimeNanoseconds
            try checkedEval(keep)
            return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e3 / Double(mixers.count)
        }
        return try? withError { fault -> [Double] in
            var all = [[Double]](repeating: [], count: sets.count)
            for t in -1 ..< 16 {
                let turn = sets.indices.map { ($0 + max(t, 0) / 2) % sets.count }
                for k in t % 2 == 0 ? turn : turn.reversed() {
                    let us = try sample(sets[k])
                    try fault.check()
                    if t >= 0 { all[k].append(us) }
                }
            }
            if Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_LAUNCH_LOG"] != nil {
                let text = all.map { let s = $0.sorted(); return String(format: "%.1f/%.1f/%.1f/%.1f", s[0], s[4], s[8], s[15]) }.joined(separator: " ")
                FileHandle.standardError.write(Data("[qwen4-chained] min/q1/median/max us: \(text)\n".utf8))
            }
            return all.map { $0.sorted().prefix(4).reduce(0, +) / 4 }
        }
    }

    static func prepareWideHC(
        _ layers: [Qwen4ExpDecoderLayer], hcWindow: Qwen4ExpHCWindow,
        finalMixer: Qwen4ExpGatedResidual? = nil
    ) {
        launchCacheLock.withLock { wideHCSets = [:] }
        guard wideHCMode != "off", !CBv2CopiedWide.widths.isEmpty, Qwen4ExpWideWindow.raceMode != "off",
            Device.defaultDevice().deviceType == .gpu, let hc4 = hcWindow.window(rows: 4)
        else { return }
        let mixers = layers.flatMap { [$0.attnHyperConnection, $0.mlpHyperConnection] }
        // The tables and their bit checks take the final mixer too; the timing
        // below stays on the layer mixers.
        let banked = mixers + finalMixerBank(finalMixer)
        let matrix = WideDown.prepare(banked)
        let liftBank = WideDown.prepare(banked, up: true)
        var expandedLift: Qwen4ExpWideWindow.MatrixBank?
        if let liftBank, Qwen4ExpWideWindow.expandedQ8 || expandedUpHybrid,
            CBv2CopiedWide.widths.contains(where: { $0 == 104 || $0 == 128 })
        {
            expandedLift = try? withError { fault -> Qwen4ExpWideWindow.MatrixBank? in
                let bank = try liftBank.expandingBytes()
                try fault.check()
                return bank
            }
        }
        let upTables = Qwen4ExpAccelUp.widths.isDisjoint(with: CBv2CopiedWide.widths) ? nil : Qwen4ExpAccelUp.Tables.make(banked)
        let frontTables = Qwen4ExpHCFront.widths.isDisjoint(with: CBv2CopiedWide.widths)
            ? [] : Qwen4ExpHCFront.Form.allCases.compactMap { Qwen4ExpHCFront.Tables.make(banked, $0) }
        let cold = mixers.count >= 24 ? (0 ..< 24).map { mixers[$0 * (mixers.count - 1) / 23] } : mixers
        func mk(_ w: Int, _ n: Int, _ seed: UInt64) -> [(MLXArray, MLXArray, MLXArray)] {
            let xs = (0 ..< n).map { i in
                let k = seed + UInt64(w * 16 + i)
                return ((MLXRandom.normal([1, w, 8192], key: MLXRandom.key(k)) * 0.25).asType(.bfloat16),
                        (MLXRandom.normal([1, w, 2048], key: MLXRandom.key(k + 1)) * 0.25).asType(.bfloat16),
                        (MLXRandom.normal([1, w, 4], key: MLXRandom.key(k + 2)) * 0.25).asType(.bfloat16))
            }
            eval(xs.flatMap { [$0.0, $0.1, $0.2] }); return xs
        }
        func ref4(_ m: Qwen4ExpGatedResidual, _ s: (MLXArray, MLXArray, MLXArray), _ w: Int, _ res: Bool) -> [(MLXArray, MLXArray, MLXArray)]? {
            Qwen4ExpHCWindow.$current.withValue(hc4) {
                let ps = stride(from: 0, to: w, by: 4).compactMap { st -> (MLXArray, MLXArray, MLXArray)? in
                    let r = st ..< st + 4
                    if res { return m.injectThenProject(branch: s.1[0..., r, 0...], hyper: s.0[0..., r, 0...], injection: s.2[0..., r, 0...]) }
                    guard let plan = m.fusedPlan(s.0[0..., r, 0...]), let inj = m.blockInjectWeight else { return nil }
                    return apply(plan, hyper: s.0[0..., r, 0...], pending: nil, norm: m.hcNorm, down: m.inputMixWeightDown, injection: inj)
                }
                return ps.count == w / 4 ? ps : nil
            }
        }
        for w in CBv2CopiedWide.widths.sorted() where w % 8 == 0 {
            // Above 32 rows the incumbent is the sliced 32-row set: no set, no wider one.
            if w > 32, launchCacheLock.withLock({ wideHCSets[32] }) == nil { continue }
            let pK = MLXFast.metalKernel(name: "qwen4_hc_wide_proj_\(w)", inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
                outputNames: ["combined", "act"], source: wideProjSource(width: w), header: wideProjHeader, ensureRowContiguous: true)
            let uK = MLXFast.metalKernel(name: "qwen4_hc_wide_up_\(w)", inputNames: ["combined", "w", "scales", "biases", "normed", "act"],
                outputNames: ["mixed", "injection"], source: wideUpSource(width: w),
                header: Qwen4ExpLaneSums.on("quad") ? upmixHeader + Qwen4ExpLaneSums.header : upmixHeader, ensureRowContiguous: true)
            var cands: [(name: String, set: WideSet)] = []
            // The split set goes first: it is checked and raced against the 4-row reference on its own,
            // so it no longer depends on the unsplit set passing its race.
            if wideHCSplit, w % 8 == 0, let upSplit = wideUpSplitSource(width: w) {
                let pK2 = MLXFast.metalKernel(name: "qwen4_hc_wide_proj_split_\(w)", inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
                    outputNames: ["combined", "act"], source: wideProjSplitSource(width: w), header: wideProjHeader, ensureRowContiguous: true)
                let uK2 = MLXFast.metalKernel(name: "qwen4_hc_wide_up_split_\(w)", inputNames: ["combined", "w", "scales", "biases", "normed", "act"],
                    outputNames: ["mixed", "injection"], source: upSplit,
                    header: Qwen4ExpLaneSums.on("quad") ? upmixHeader + Qwen4ExpLaneSums.header : upmixHeader, ensureRowContiguous: true)
                let linear = w <= 32 || w == 96
                let up2 = uK2.prepare(template: [("T", DType.bfloat16)],
                    grid: (32, 16 * 129 * (linear ? (w == 24 ? 3 : 4) : 1), linear ? 1 : w / 8),
                    threadGroup: (32, 16, 1),
                    outputShapes: [[1, w, 2048], [1, w, 4]], outputDTypes: [.bfloat16, .bfloat16])
                cands.append((name: "split", set: WideSet(
                    proj: pK2.prepare(template: [("T", DType.bfloat16)], grid: (32, 8 * 132 * (w / 8), 1), threadGroup: (32, 8, 1),
                        outputShapes: [[1, w, 260], [1, w, 256]], outputDTypes: [.bfloat16, .bfloat16]),
                    up: up2, sums: false)))
                if wideLanesEnabled {
                    let pK3 = MLXFast.metalKernel(name: "qwen4_hc_wide_proj_lanes_\(w)", inputNames: ["x", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
                        outputNames: ["combined", "act"], source: wideLaneSource(width: w), header: w <= 32
                            ? wideLaneHeader.replacingOccurrences(of: "unroll(disable)", with: "unroll_count(2)")
                            : wideLaneHeader, ensureRowContiguous: true)
                    cands.append((name: "lanes", set: WideSet(
                        proj: pK3.prepare(template: [("T", DType.bfloat16)], grid: (32, (w / 4) * (w <= 32 ? 65 : 33), 1), threadGroup: (32, 1, 1),
                            outputShapes: [[1, w, 260], [1, w, 256]], outputDTypes: [.bfloat16, .bfloat16]),
                        up: up2, sums: false)))
                    if wideSumsEnabled {
                        cands.append((name: "lane_sums", set: wideSummedSet(w, upSplit: upSplit)))
                        if w == 128, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_QUARTERS"),
                            let quarters = wideUpSplitSource(width: w, quarters: true)
                        {
                            cands.append((name: "lane_quarters",
                                set: wideSummedSet(w, upSplit: quarters, quarters: true)))
                        }
                        if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_HC_SINGLE_READ"),
                            let single = wideUpSplitSource(width: w, singleRead: true)
                        {
                            cands.append((name: "lane_single",
                                set: wideSummedSet(w, upSplit: single, singleRead: true)))
                        }
                    }
                }
            }
            if w == 32 { cands.append((name: "fused", set: WideSet(
                proj: pK.prepare(template: [("T", DType.bfloat16)], grid: (32, 8 * 132, 1), threadGroup: (32, 8, 1),
                    outputShapes: [[1, w, 260], [1, w, 256]], outputDTypes: [.bfloat16, .bfloat16]),
                up: uK.prepare(template: [("T", DType.bfloat16)], grid: (32, 4 * 513, 1), threadGroup: (32, 4, 1),
                    outputShapes: [[1, w, 2048], [1, w, 4]], outputDTypes: [.bfloat16, .bfloat16]), sums: false))) }
            let samples = mk(w, min(6, cold.count), 0x5748_4300)
            if let matrix, let down = WideDown.make(w, bank: matrix),
                var candidate = cands.first(where: { $0.name == "lane_quarters" })?.set
                    ?? cands.first(where: { $0.name == "lane_sums" })?.set,
                down.agrees(banked, inputs: samples.map { $0.0 }, using: candidate.proj)
            {
                candidate.down = down
                cands.append((name: "down_fragments", set: candidate))
            }
            if let liftBank, let lift = WideUp.make(w, bank: liftBank),
                var candidate = cands.first(where: { $0.name == "lane_quarters" })?.set
                    ?? cands.first(where: { $0.name == "lane_sums" })?.set,
                lift.agrees(banked, inputs: samples.map { $0.0 }, using: candidate.up)
            {
                candidate.lift = lift
                cands.append((name: "up_fragments", set: candidate))
                if let down = cands.first(where: { $0.name == "down_fragments" })?.set.down {
                    candidate.down = down
                    cands.append((name: "both_fragments", set: candidate))
                    if (w == 104 || w == 128), Qwen4ExpWideWindow.expandedQ8, let expandedLift,
                        let alt = WideUp.make(w, bank: expandedLift),
                        alt.agrees(banked, inputs: samples.map { $0.0 }, using: candidate.up)
                    {
                        candidate.lift = alt
                        cands.append((name: "expanded_fragments", set: candidate))
                    }
                }
            }
            // The smaller tiles race beside the original fragments, so a width where they
            // are slower keeps the original fragments rather than falling back to lanes.
            if smallFragmentsEnabled, smallFragmentWidths.contains(w), let matrix, let liftBank,
                var candidate = cands.first(where: { $0.name == "lane_quarters" })?.set
                    ?? cands.first(where: { $0.name == "lane_sums" })?.set,
                let down = WideDown.make(w, bank: matrix, small: true),
                let lift = WideUp.make(w, bank: liftBank, small: true),
                down.agrees(banked, inputs: samples.map { $0.0 }, using: candidate.proj),
                lift.agrees(banked, inputs: samples.map { $0.0 }, using: candidate.up)
            {
                candidate.down = down
                candidate.lift = lift
                cands.append((name: "small_fragments", set: candidate))
                // `DARKBLOOM_QWEN4_HC_SPLIT_INJECT=0`: no `split_fragments` candidate at 24 rows (on by default).
                if w == 24, Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_SPLIT_INJECT"] != "0",
                    let split = WideDown.make(w, bank: matrix, small: true, split: true),
                    split.agrees(banked, inputs: samples.map { $0.0 }, using: candidate.proj)
                {
                    var alternate = candidate
                    alternate.down = split
                    cands.append((name: "split_fragments", set: alternate))
                }
            }
            if tunedDownEnabled, w == 104 || w == 128, let matrix,
                var candidate = cands.first(where: { $0.name == "small_fragments" })?.set,
                let tuned = w == 104 ? WideDown.panelsFirstKernel : WideDown.unroll2Kernel,
                let down = WideDown.make(w, bank: matrix, small: true, tuned: tuned),
                down.agrees(banked, inputs: samples.map { $0.0 }, using: candidate.proj)
            {
                candidate.down = down
                cands.append((name: "small_fragments_tuned", set: candidate))
            }
            if tunedDownEnabled, groupedPanelsEnabled, w == 104 || w == 128, let matrix,
                var candidate = cands.first(where: { $0.name == "small_fragments" })?.set,
                let tuned = w == 104 ? WideDown.panels8Kernel : WideDown.panels4Kernel,
                let down = WideDown.make(w, bank: matrix, small: true, tuned: tuned),
                down.agrees(banked, inputs: samples.map { $0.0 }, using: candidate.proj)
            {
                candidate.down = down
                cands.append((name: "small_fragments_grouped", set: candidate))
            }
            for name in ["small_fragments_tuned", "small_fragments_grouped"] {
                if expandedUpHybrid, w == 104 || w == 128, let expandedLift,
                    var candidate = cands.first(where: { $0.name == name })?.set,
                    let lift = WideUp.make(w, bank: expandedLift, small: true),
                    lift.agrees(banked, inputs: samples.map { $0.0 }, using: candidate.up)
                {
                    candidate.lift = lift
                    cands.append((name: name + "_expanded", set: candidate))
                }
            }
            func exact(_ set: WideSet) -> Int? {
                var checks = 0
                for (i, s) in samples.enumerated() {
                    for res in [false, true] {
                        // A launch the device cannot run drops the candidate here.
                        let same: Bool? = try? withError { fault -> Bool in
                            guard let g = applyWide(cold[i], hyper: s.0, pending: res ? (s.1, s.2) : nil, using: set),
                                  let ps = ref4(cold[i], s, w, res) else { return false }
                            let r = (concatenated(ps.map(\.0), axis: 1), concatenated(ps.map(\.1), axis: 1), concatenated(ps.map(\.2), axis: 1))
                            let eq: [MLXArray] = [arrayEqual(g.0.view(dtype: .uint16), r.0.view(dtype: .uint16)),
                                      arrayEqual(g.1.view(dtype: .uint16), r.1.view(dtype: .uint16)),
                                      arrayEqual(g.2.view(dtype: .uint16), r.2.view(dtype: .uint16))]
                            try checkedEval(eq)
                            try fault.check()
                            return eq.allSatisfy { $0.item(Bool.self) }
                        }
                        guard same == true else { return nil }
                        checks += 1
                    }
                }
                return checks
            }
            var report: [String] = []
            let passed = cands.filter { c in
                let n = exact(c.set)
                report.append("\(c.name) " + (n.map { "\($0) checks exact" } ?? "mismatch"))
                return n != nil
            }
            var chosen: (name: String, set: WideSet)? = nil
            if wideHCMode == "force" {
                chosen = passed.first
            } else if !passed.isEmpty {
                let xs = mk(w, 2, 0x5748_5000)
                // The matrix-unit up projection, where it would serve, in every timed set.
                let raceTiles: Qwen4ExpAccelUp.Plan? = w == 24 ? nil : upTables.flatMap { Qwen4ExpAccelUp.makePlan(rows: w, tables: $0) }.flatMap { p in
                    passed.first(where: { !$0.set.sums }).flatMap { p.differs(banked, inputs: samples.map { $0.0 }, reference: $0.set.up) == nil ? p : nil }
                }
                func sweep(_ set: WideSet?) -> Double {
                    if WideDown.chainedRace {
                        let set = set.map { s -> WideSet in var t = s; if let raceTiles { t.tiles = raceTiles }; return t }
                        // All mixers in one evaluation, each input waiting for the previous mixer's
                        // output (plus zero times one of its values), as decode runs them.
                        var keep = [MLXArray](), prev: MLXArray? = nil
                        for (idx, m) in cold.enumerated() {
                            let s = xs[idx & 1]
                            let hyper = prev.map { s.0 + $0 * MLXArray(Float(0)).asType(.bfloat16) } ?? s.0
                            var out = [MLXArray]()
                            if let set, let g = applyWide(m, hyper: hyper, pending: (s.1, s.2), using: set) { out = [g.0, g.1, g.2] }
                            else if w > 32, w % 32 == 0 {
                                if let g = applyWide(m, hyper: hyper, pending: (s.1, s.2)) { out = [g.0, g.1, g.2] }
                            } else if let ps = ref4(m, (hyper, s.1, s.2), w, true) { out = ps.flatMap { [$0.0, $0.1, $0.2] } }
                            guard out.count >= 2 else { return .infinity }
                            keep += out
                            prev = out[1][0..., 0 ..< 1, 0 ..< 1]
                        }
                        let t0 = DispatchTime.now().uptimeNanoseconds
                        eval(keep)
                        return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                    }
                    var ns: UInt64 = 0
                    for (idx, m) in cold.enumerated() {
                        let s = xs[idx & 1], t0 = DispatchTime.now().uptimeNanoseconds
                        if let set, let g = applyWide(m, hyper: s.0, pending: (s.1, s.2), using: set) { eval(g.0, g.1, g.2) }
                        else if w > 32, w % 32 == 0 {
                            if let g = applyWide(m, hyper: s.0, pending: (s.1, s.2)) { eval(g.0, g.1, g.2) }
                        } else if let ps = ref4(m, s, w, true) { eval(ps.flatMap { [$0.0, $0.1, $0.2] }) }
                        ns += DispatchTime.now().uptimeNanoseconds - t0
                    }
                    return Double(ns) / 1e6
                }
                // Each candidate is timed against the incumbent (the 4-row reference, or the
                // 32-row slices above 32 rows) in alternating order.
                func race() -> [Double] {
                    _ = sweep(nil); for c in passed { _ = sweep(c.set) }
                    var bt = 0.0, ft = [Double](repeating: 0, count: passed.count)
                    for it in 0 ..< 4 {
                        if it % 2 == 0 { bt += sweep(nil); for (k, c) in passed.enumerated() { ft[k] += sweep(c.set) } }
                        else { for (k, c) in passed.enumerated().reversed() { ft[k] += sweep(c.set) }; bt += sweep(nil) }
                    }
                    return ft.map { bt > 0 ? $0 / bt : 9.9 }
                }
                var ratios = race()
                // One re-race when the best ratio lands just above the cutoff (2 of 29 local loads read 1.05-1.06).
                if let best = ratios.min(), best >= 0.985, best < 1.15 {
                    ratios = race(); report.append("re-raced")
                }
                for (k, c) in passed.enumerated() { report.append(String(format: "%@ ratio=%.4f", c.name, ratios[k])) }
                if let k = ratios.indices.min(by: { ratios[$0] < ratios[$1] }), ratios[k] < 0.985 {
                    chosen = passed[k]
                    let near = preferredSets.lazy.compactMap { name in
                        passed.indices.first { passed[$0].name == name && ratios[$0] < 0.985 && ratios[$0] <= ratios[k] * 1.02 }
                    }.first
                    if let near, near != k {
                        chosen = passed[near]
                        report.append("preferred \(passed[near].name)")
                    }
                }
                // Extra down launches on the chosen set, or, when it has no fragment down launch, on the
                // fastest passed set with one: bit checks (one launch per mixer, then all mixers in one
                // evaluation), the complete HC checks, then single launches timed against that set's
                // own down launch.
                let host: (name: String, set: WideSet)? = chosen.flatMap { c in
                    c.set.down != nil ? .some(c)
                        : passed.indices.filter({ passed[$0].set.down != nil })
                            .min(by: { ratios[$0] < ratios[$1] }).map({ passed[$0] })
                }
                if WideDown.extraEnabled, let picked = chosen, let host, let current = host.set.down, let matrix,
                    let shapes = WideDown.offeredShapes[w],
                    let args = WideDown.arguments(cold, inputs: xs.map { $0.0 }, width: w)
                {
                    var arms: [(name: String, down: WideDown)] = []
                    for (p, q, s) in shapes {
                        let name = "down_\(p)x\(q)" + (s > 1 ? "_split\(s)" : "_u4")
                        guard let d = s > 1 ? WideDown.makeSplit(w, bank: matrix, p: p, q: q, s: s)
                            : WideDown.makeUnrolled(w, bank: matrix, p: p, q: q)
                        else { continue }
                        var set = host.set
                        set.down = d
                        guard d.agrees(banked, inputs: samples.map { $0.0 }, using: host.set.proj),
                            d.agreesAtOnce(banked, inputs: samples.map { $0.0 }, using: host.set.proj),
                            let n = exact(set), d.idle
                        else { report.append("\(name) mismatch"); continue }
                        report.append("\(name) \(n) checks exact")
                        arms.append((name: name, down: d))
                    }
                    if !arms.isEmpty {
                        // Per-launch time of chained launches (one evaluation each), 8 samples per
                        // launch in alternating order; a single launch per evaluation would mostly
                        // time the host round trip.
                        let all = [current] + arms.map(\.down)
                        for d in all { _ = d.chained(args) }
                        var t = [[Double]](repeating: [], count: all.count)
                        for it in 0 ..< 8 {
                            for k in (it % 2 == 0 ? Array(all.indices) : Array(all.indices.reversed())) {
                                if let v = all[k].chained(args) { t[k].append(v) }
                            }
                        }
                        let med = t.map { $0.isEmpty ? Double.infinity : $0.sorted()[$0.count / 2] }
                        var best: Int? = nil
                        for (k, arm) in arms.enumerated() {
                            let r = med[k + 1] / med[0]
                            report.append(String(format: "%@ %.1f us vs %.1f us ratio=%.4f", arm.name, med[k + 1], med[0], r))
                            if r < 0.99, best.map({ med[k + 1] < med[$0 + 1] }) ?? true { best = k }
                        }
                        if WideDown.extraForced { best = 0 }
                        if let k = best, arms[k].down.idle {
                            var set = host.set
                            set.down = arms[k].down
                            let name = host.name + "+" + arms[k].name
                            if host.name == picked.name || WideDown.extraForced {
                                chosen = (name: name, set: set)
                            } else {
                                // The chosen set has no fragment down launch: time the two sets in turn,
                                // 24 chained mixers per evaluation.
                                func chainedSweep(_ s: WideSet) -> Double {
                                    var keep = [MLXArray](), prev: MLXArray? = nil
                                    for (idx, m) in cold.enumerated() {
                                        let x = xs[idx & 1]
                                        let hyper = prev.map { x.0 + $0 * MLXArray(Float(0)).asType(.bfloat16) } ?? x.0
                                        guard let g = applyWide(m, hyper: hyper, pending: (x.1, x.2), using: s) else { return .infinity }
                                        keep += [g.0, g.1, g.2]
                                        prev = g.1[0..., 0..., 0 ..< 1]
                                    }
                                    let t0 = DispatchTime.now().uptimeNanoseconds
                                    eval(keep)
                                    return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                                }
                                _ = chainedSweep(picked.set); _ = chainedSweep(set)
                                var a = 0.0, b = 0.0
                                for it in 0 ..< 8 {
                                    if it % 2 == 0 { a += chainedSweep(picked.set); b += chainedSweep(set) } else { b += chainedSweep(set); a += chainedSweep(picked.set) }
                                }
                                report.append(String(format: "%@ vs %@ ratio=%.4f", name, picked.name, a > 0 ? b / a : 9.9))
                                if a > 0, b / a < 0.99 { chosen = (name: name, set: set) }
                            }
                        }
                    }
                }
            }
            // The up projection on the matrix units goes on top of the chosen set. No race: it took 12.4, 28.3 and 31.3 us against 14.5, 42.4
            // and 51.6 at 32, 104 and 128 rows in every serial run, and races at load have picked slower kernels by chance.
            // The single product first; the two products where it is off or fails a check.
            for single in [true, false] {
                guard w != 24, let base = chosen, base.set.tiles == nil, let upTables,
                    let tiles = Qwen4ExpAccelUp.makePlan(rows: w, tables: upTables, single: single),
                    let plain = passed.first(where: { !$0.set.sums })?.set.up
                else { continue }
                var set = base.set
                set.tiles = tiles
                let fault = tiles.differs(banked, inputs: samples.map { $0.0 }, reference: plain) ?? (exact(set) == nil ? "the whole mixer differs" : nil)
                Qwen4ExpAccelUp.say("\(w) rows\(single ? ", one product" : ""): \(fault.map { "not used, \($0)" } ?? "bit-exact on \(banked.count) mixers, serves")")
                if fault == nil { chosen = (name: base.name + "+up_tiles", set: set) }
            }
            // The same up in larger tiles and in several small ones: each checked as the one above, then all race as a round runs them. A tile has to
            // be 1 % faster than the small one, whole mixers against whole mixers.
            // Of the tiles beside each other two mixers are checked before the race, and all of them before one serves.
            var upForms = [Qwen4ExpAccelUp.Plan]()
            var upProof: ((Qwen4ExpAccelUp.Plan) -> String?)?
            if let base = chosen, let small = base.set.tiles, small.single, let upTables, let plain = passed.first(where: { !$0.set.sums })?.set.up {
                var arms = [(name: base.name, set: base.set)], verdicts = [Qwen4ExpAccelUp.Tile: String]()
                let whole = Qwen4ExpAccelUp.largeTiles + Qwen4ExpAccelUp.togetherTiles(w), inputs = samples.map { $0.0 }
                func proof(_ plan: Qwen4ExpAccelUp.Plan) -> String? {
                    if plan.tile == .small || whole.contains(plan.tile) { return nil }  // checked before the race
                    if verdicts[plan.tile] == nil { verdicts[plan.tile] = plan.differs(banked, inputs: inputs, reference: plain) ?? "" }
                    return verdicts[plan.tile].flatMap { $0.isEmpty ? nil : $0 }
                }
                upProof = proof
                for tile in whole + Qwen4ExpAccelUp.besideTiles(w) {
                    guard let tiles = Qwen4ExpAccelUp.makePlan(rows: w, tables: upTables, single: true, tile: tile) else { continue }
                    var set = base.set
                    set.tiles = tiles
                    let mixers = whole.contains(tile) ? banked : Array(banked.prefix(2))
                    if let fault = tiles.differs(mixers, inputs: inputs, reference: plain) ?? (exact(set) == nil ? "the whole mixer differs" : nil) {
                        Qwen4ExpAccelUp.say("\(w) rows, \(tile.name): not used, \(fault)")
                    } else {
                        arms.append((name: base.name + "_" + tile.name, set: set))
                    }
                }
                if let times = chainedTimes(arms.map(\.set), mixers: cold, inputs: mk(w, 2, 0x5748_5000)) {
                    let given = Qwen4ExpAccelUp.togetherForced ? arms.firstIndex { $0.set.tiles?.tile.several == true } : nil
                    var serves = given ?? 0
                    for i in times.indices.sorted(by: { times[$0] < times[$1] }) where given == nil && times[i] < 0.99 * times[0] {
                        if let tiles = arms[i].set.tiles, proof(tiles) == nil { serves = i; break }
                    }
                    chosen = arms[serves]
                    upForms = arms.compactMap(\.set.tiles)
                    Qwen4ExpAccelUp.say("\(w) rows, us a mixer: " + zip(arms, times).map { String(format: "%@ %.1f", $0.set.tiles?.tile.name ?? "", $1) }.joined(separator: ", ")
                        + "; \(arms[serves].set.tiles?.tile.name ?? "") serves")
                }
            }
            // The race above also times each set's own up launch, which the matrix units then replace, and one mixer an evaluation, which is
            // mostly the host's round trip. So the down launches race once more, as they serve: with that up, all mixers one after the other.
            // A scalar winner can use an up tile without providing the extra sums
            // required by the fragment and deferred down projections. Build those
            // alternatives on a checked summed set and keep the winner as control.
            func chainBase(_ pick: WideSet) -> WideSet? {
                if pick.down != nil { return pick }
                guard w == 104 || w == 128, let tiles = pick.tiles,
                    var host = passed.first(where: { $0.set.sums && $0.set.down != nil })?.set
                else { return nil }
                host.tiles = tiles
                return exact(host) == nil ? nil : host
            }
            if wideHCChained, wideHCMode == "race", let picked = chosen,
                let tiles = picked.set.tiles, let host = chainBase(picked.set)
            {
                var arms = [picked]
                // A rescheduled small-tile down (iwantaname21) has the small tiles' shape but another
                // launch order: the plain small tiles still race against it.
                let rescheduled = ["small_fragments_tuned", "small_fragments_grouped"].contains { picked.name.hasPrefix($0) }
                for name in ["both_fragments", "small_fragments", "down_fragments"] {
                    guard let other = passed.first(where: { $0.name == name }), let down = other.set.down,
                        rescheduled || !arms.contains(where: { $0.set.down?.shape == down.shape })
                    else { continue }
                    var set = host
                    set.down = down
                    if exact(set) == nil { report.append("\(name)+up_tiles mismatch"); continue }
                    arms.append((name: name + "+up_tiles", set: set))
                }
                // The rescheduled small-tile downs race here as well, each checked whole on the set that serves now.
                for name in ["small_fragments_tuned", "small_fragments_grouped"] {
                    guard let other = passed.first(where: { $0.name == name }), let down = other.set.down,
                        !picked.name.hasPrefix(name + "+"), !picked.name.hasPrefix(name + "_expanded+")
                    else { continue }
                    var set = picked.set
                    set.down = down
                    if exact(set) != nil { arms.append((name: name + "+up_tiles", set: set)) } else { report.append("\(name)+up_tiles mismatch") }
                }
                if let matrix {
                    if w == 104 || w == 128, let down = WideDown.make(w, bank: matrix, tile: (1, 2)) {
                        if down.agrees(banked, inputs: samples.map { $0.0 }, using: host.proj) {
                            var set = host
                            set.down = down
                            if exact(set) != nil { arms.append((name: "down_1x2+up_tiles", set: set)) }
                        } else { report.append("down_1x2 mismatch") }
                    }
                    for (p, q, parts) in (WideLate.shapes[w] ?? []) where tiles.single {
                        let name = "late_\(p)x\(q)_\(parts)"
                        guard let late = WideLate.make(w, bank: matrix, p: p, q: q, parts: parts) else { report.append("\(name) not built"); continue }
                        var set = host
                        set.late = late
                        set.lateOnly = true
                        // Every mixer against the set that serves now, then the whole mixer against the 4-row reference as above.
                        let same = try? withError { fault -> Bool in
                            for (i, m) in banked.enumerated() {
                                let x = samples[i % samples.count].0
                                let inject = m.blockInjectWeight as? QuantizedLinear ?? mixers.lazy.compactMap { $0.blockInjectWeight as? QuantizedLinear }.first
                                guard let a = applyWide(m, hyper: x, pending: nil, using: picked.set, injection: inject),
                                    let b = applyWide(m, hyper: x, pending: nil, using: set, injection: inject)
                                else { return false }
                                let equal = [arrayEqual(a.1.view(dtype: .uint16), b.1.view(dtype: .uint16)), arrayEqual(a.2.view(dtype: .uint16), b.2.view(dtype: .uint16))]
                                try checkedEval(equal)
                                try fault.check()
                                guard equal.allSatisfy({ $0.item(Bool.self) }) else { return false }
                            }
                            return true
                        }
                        guard same == true, exact(set) != nil else { report.append("\(name) mismatch"); continue }
                        set.lateOnly = false
                        report.append("\(name) exact on \(banked.count) mixers")
                        arms.append((name: name + "+up_tiles", set: set))
                    }
                }
                if WideLate.mode == "force", let late = arms.first(where: { $0.set.late != nil }) {
                    chosen = late
                } else if let times = chainedTimes(arms.map(\.set), mixers: cold, inputs: mk(w, 2, 0x5748_5000)) {
                    for (arm, t) in zip(arms, times) { report.append(String(format: "%@ chained %.1f us", arm.name, t)) }
                    if let k = times.indices.min(by: { times[$0] < times[$1] }) { chosen = arms[k] }
                }
            }
            // Norm, down projection and rows pass on the matrix units (`Qwen4ExpHCFront`), on top of what serves now, which stays the way round.
            // Whole mixers race as a round runs them, on streams that leave as many outputs open as recorded ones.
            // Forms `pieces` and `runs`, each with its tile groups: all race together.
            if !frontTables.isEmpty, let base = chosen, base.set.tiles?.single == true {
                let probeInputs = [samples[0].0] + Qwen4ExpHCFront.probes(w)
                let quickMixers = Array(banked.prefix(2))
                var candidates = [(front: Qwen4ExpHCFront.Plan, set: WideSet)]()
                var firstFault: String?
                var fronts = [Qwen4ExpHCFront.Plan]()
                for tables in frontTables {
                    let runs = tables.form == .runs, norms: [Bool] = runs && Qwen4ExpHCFront.pairedNorm ? [false, true] : [false]
                    for group in runs ? Qwen4ExpHCFront.runsGroups : Qwen4ExpHCFront.candidateGroups {
                        for pairedNorm in norms {
                            guard let plan = Qwen4ExpHCFront.makePlan(rows: w, tables: tables, group: group, pairedNorm: pairedNorm) else { continue }
                            fronts.append(plan)
                        }
                    }
                }
                for front in fronts {
                    if let fault = frontFault(front, base.set, mixers: quickMixers, inputs: probeInputs, branch: samples[0].1, inject: samples[0].2) {
                        if firstFault == nil { firstFault = "\(front.label): \(fault)" }
                        continue
                    }
                    var set = base.set
                    set.front = front
                    set.lateOnly = true
                    candidates.append((front, set))
                }
                if candidates.isEmpty {
                    if let firstFault { Qwen4ExpHCFront.say("W=\(w): not used, \(firstFault)") }
                } else {
                    let xs = mk(w, 2, 0x5748_5000)
                    let streams = cold.enumerated().compactMap { i, m in
                        Qwen4ExpHCFront.recordedLike(m, xs[i % 2].0).map { ($0, xs[i % 2].1, xs[i % 2].2) }
                    }
                    eval(streams.map { $0.0 })
                    let times = streams.count == cold.count ? chainedTimes([base.set] + candidates.map(\.set), mixers: cold, inputs: streams) : nil
                    let ranked: [(index: Int, time: Double?)] = times.map { ts in
                        candidates.indices.map { ($0, ts[$0 + 1]) }.sorted { $0.1 < $1.1 }
                    } ?? candidates.indices.map { ($0, nil) }
                    var winner: (front: Qwen4ExpHCFront.Plan, set: WideSet, time: Double?)?
                    var lastFault: String?
                    for item in ranked {
                        let beats = Qwen4ExpHCFront.forced || (times != nil && (item.time ?? .infinity) < 0.99 * (times?[0] ?? 0))
                        guard beats else { continue }
                        let cand = candidates[item.index]
                        let fault = frontFault(cand.front, base.set, mixers: banked, inputs: probeInputs, branch: samples[0].1, inject: samples[0].2)
                            ?? (exact(cand.set) == nil ? "the whole mixer differs" : nil)
                        if let fault {
                            lastFault = "\(cand.front.label): \(fault)"
                            continue
                        }
                        var kept = cand.set
                        kept.lateOnly = false
                        winner = (cand.front, kept, item.time)
                        break
                    }
                    let summary = times.map { ts in
                        let parts = candidates.indices.map { String(format: "%@ %.1f", candidates[$0].front.label, ts[$0 + 1]) }.joined(separator: ", ")
                        return String(format: "base %.1f us [%@]", ts[0], parts)
                    } ?? "not timed"
                    if var winner {
                        for detail in Qwen4ExpHCFront.Detail.allCases {
                            guard let next = winner.front.refined(detail) else { continue }
                            let fault = frontFault(next, base.set, mixers: banked, inputs: probeInputs, branch: samples[0].1, inject: samples[0].2)
                            Qwen4ExpHCFront.say("W=\(w): \(detail.rawValue) " + (fault.map { "not used, " + $0 } ?? "bit-exact on \(banked.count) mixers, serves"))
                            if fault == nil { (winner.front, winner.set.front) = (next, next) }
                        }
                        chosen = (name: base.name + "+front(\(winner.front.label))", set: winner.set)
                        Qwen4ExpHCFront.say("W=\(w): bit-exact on \(banked.count) mixers, \(summary) -> \(winner.front.label) serves")
                    } else if let lastFault {
                        Qwen4ExpHCFront.say("W=\(w): not used, \(lastFault) (\(summary))")
                    } else {
                        Qwen4ExpHCFront.say("W=\(w): \(summary), present launches stay")
                    }
                }
            }
            // The front that serves against itself with another launch for the injection, which runs beside the product.
            if let now = chosen, let front = now.set.front, let other = front.injectingByColumn() {
                let xs = mk(w, 2, 0x5748_5000)
                let streams = cold.enumerated().compactMap { i, m in
                    Qwen4ExpHCFront.recordedLike(m, xs[i % 2].0).map { ($0, xs[i % 2].1, xs[i % 2].2) }
                }
                eval(streams.map { $0.0 })
                var present = now.set, set = now.set
                present.lateOnly = true
                set.lateOnly = true
                set.front = other
                if let fault = frontFault(other, now.set, mixers: banked, inputs: [samples[0].0] + Qwen4ExpHCFront.probes(w), branch: samples[0].1, inject: samples[0].2)
                    ?? (exact(set) == nil ? "the whole mixer differs" : nil)
                {
                    Qwen4ExpHCFront.say("W=\(w), injection by column: not used, \(fault)")
                } else if streams.count == cold.count, let times = chainedTimes([present, set], mixers: cold, inputs: streams) {
                    let serves = times[1] < 0.995 * times[0]
                    set.lateOnly = false
                    if serves { chosen = (name: now.name + "+inject4", set: set) }
                    Qwen4ExpHCFront.say(String(format: "W=%d, injection by column: bit-exact, %.1f us a mixer against %.1f, ", w, times[1], times[0]) + (serves ? "serves" : "stays out"))
                }
            }
            // In a round this front makes the rows pass of the up projection, so the checked forms of the up race once more behind it, on the streams
            // of the front's race. The fastest serves.
            if let now = chosen, now.set.front != nil, let present = now.set.tiles?.tile, upForms.count > 1, !Qwen4ExpAccelUp.togetherForced {
                let xs = mk(w, 2, 0x5748_5000)
                let streams = cold.enumerated().compactMap { i, m in
                    Qwen4ExpHCFront.recordedLike(m, xs[i % 2].0).map { ($0, xs[i % 2].1, xs[i % 2].2) }
                }
                eval(streams.map { $0.0 })
                let sets = upForms.map { form -> WideSet in
                    var set = now.set
                    set.tiles = form
                    set.lateOnly = true
                    return set
                }
                if streams.count == cold.count, let times = chainedTimes(sets, mixers: cold, inputs: streams) {
                    var name = present.name, faults = [String]()
                    for i in times.indices.sorted(by: { times[$0] < times[$1] }) {
                        let form = upForms[i]
                        if form.tile == present { break }
                        if let fault = upProof?(form) ?? (exact(sets[i]) == nil ? "the whole mixer differs" : nil) {
                            faults.append("; \(form.tile.name) not used, \(fault)")
                            continue
                        }
                        var set = sets[i]
                        set.lateOnly = false
                        name = form.tile.name
                        chosen = (name: now.name + "+up(\(name))", set: set)
                        break
                    }
                    Qwen4ExpAccelUp.say("\(w) rows behind the front, us a mixer: " + zip(upForms, times).map { String(format: "%@ %.1f", $0.tile.name, $1) }.joined(separator: ", ")
                        + "; \(name) serves" + faults.joined())
                }
            }
            // The opening round has no matrix-unit up yet. Its sets race once more, all mixers chained, and each set with a fragment down launch also
            // with the unrolled one in 3x1 tiles.
            if wideHCChained, wideHCMode == "race", WideDown.unrolledEnabled, w == 24, let matrix, let picked = chosen, picked.set.tiles == nil {
                let hosts = passed.filter { $0.set.down != nil && $0.set.sums }
                var arms = [picked] + hosts.filter { $0.name != picked.name }
                if let first = hosts.first, let down = WideDown.make(w, bank: matrix, tile: (3, 1), unrolled: true) {
                    if down.agrees(banked, inputs: samples.map { $0.0 }, using: first.set.proj) {
                        for host in hosts {
                            var set = host.set
                            set.down = down
                            if exact(set) != nil { arms.append((name: host.name + "+3x1_u4", set: set)) } else { report.append("\(host.name)+3x1_u4 mismatch") }
                        }
                    } else { report.append("3x1_u4 mismatch") }
                }
                if let times = chainedTimes(arms.map(\.set), mixers: cold, inputs: mk(w, 2, 0x5748_5000)) {
                    for (arm, t) in zip(arms, times) { report.append(String(format: "%@ chained %.1f us", arm.name, t)) }
                    if let k = times.indices.min(by: { times[$0] < times[$1] }) { chosen = arms[k] }
                }
            }
            if var fusedSet = chosen?.set, fusedNormDownEnabled, w == 104 || w == 128,
                let plainFused = fusedNormDown(width: w, sums: fusedSet.sums, residual: false),
                let residualFused = fusedNormDown(width: w, sums: fusedSet.sums, residual: true)
            {
                fusedSet.fusedPlain = plainFused
                fusedSet.fusedResidual = residualFused
                if exact(fusedSet) != nil {
                    let xs = mk(w, 2, 0x5748_6000)
                    func sweepFused(_ set: WideSet?) -> Double {
                        var ns: UInt64 = 0
                        for (idx, m) in cold.enumerated() {
                            let s = xs[idx & 1], t0 = DispatchTime.now().uptimeNanoseconds
                            for res in [false, true] {
                                if let set, let g = applyWide(m, hyper: s.0, pending: res ? (s.1, s.2) : nil, using: set) {
                                    eval(g.0, g.1, g.2)
                                }
                            }
                            ns += DispatchTime.now().uptimeNanoseconds - t0
                        }
                        return Double(ns) / 1e6
                    }
                    _ = sweepFused(chosen?.set); _ = sweepFused(fusedSet)
                    var bt = 0.0, ft = 0.0
                    for it in 0 ..< 3 {
                        if it % 2 == 0 { bt += sweepFused(chosen?.set); ft += sweepFused(fusedSet) }
                        else { ft += sweepFused(fusedSet); bt += sweepFused(chosen?.set) }
                    }
                    let ratio = bt > 0 ? ft / bt : 9.9
                    let use = ratio < 0.985
                    FileHandle.standardError.write(Data(String(format: "[qwen4-hc-fused] W=%d norm+down ratio=%.4f -> %@\n", w, ratio, use ? "on" : "off").utf8))
                    if use { chosen = (name: (chosen?.name ?? "set") + "+normdown", set: fusedSet) }
                } else {
                    FileHandle.standardError.write(Data("[qwen4-hc-fused] W=\(w) norm+down mismatch -> off\n".utf8))
                }
            }
            // Then the matrix-unit up on top of the winner, against it.
            if wideHCMode == "race", w == 24, Qwen4ExpAccelUp.opening, let base = chosen, base.set.tiles == nil, let upTables,
                let tiles = Qwen4ExpAccelUp.makePlan(rows: w, tables: upTables, single: true), let plain = passed.first(where: { !$0.set.sums })?.set.up
            {
                var set = base.set
                set.tiles = tiles
                if let fault = tiles.differs(banked, inputs: samples.map { $0.0 }, reference: plain) ?? (exact(set) == nil ? "the whole mixer differs" : nil) {
                    Qwen4ExpAccelUp.say("\(w) rows: not used, \(fault)")
                } else if let times = chainedTimes([base.set, set], mixers: cold, inputs: mk(w, 2, 0x5748_5000)) {
                    let serves = times[1] < 0.99 * times[0]
                    Qwen4ExpAccelUp.say("\(w) rows: bit-exact on \(banked.count) mixers, " + String(format: "%.1f us a mixer against %.1f, ", times[1], times[0])
                        + (serves ? "serves" : "present launches stay"))
                    if serves { chosen = (name: base.name + "+up_tiles", set: set) }
                }
            }
            launchCacheLock.withLock { wideHCSets[w] = chosen?.set }
            FileHandle.standardError.write(Data("[qwen4-wide-hc] W=\(w): \(report.joined(separator: ", ")) -> \(chosen.map { "\($0.name) ENABLED" } ?? "off")\n".utf8))
        }
    }
}
