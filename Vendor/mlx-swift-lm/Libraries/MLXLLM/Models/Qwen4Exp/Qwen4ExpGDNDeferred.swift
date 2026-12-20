// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Deferred GDN state stack + one-kernel replay fold for the MTP verify window.
//
// The stacked verify launch (`Qwen4ExpGDNFusedStep`) writes the fp32 recurrent
// state after EVERY window position (S x 2 MiB a layer, 30 layers), of which
// finalize keeps one. Here the verify launch writes only the state after the
// last position, plus a small "tape" of the per-position values the recurrence
// consumed (conv+SiLU+L2-normed q/k, v at the types the kernel keeps them,
// decay and beta; about 3 KiB a head). Full acceptance commits the last state
// as is. A strict accepted prefix `keep < S` commits `fold(base, tape, keep)`:
// ONE kernel per layer that replays the first `keep` positions in registers
// with the verify kernel's own recurrence (Kahan kv_mem, same simd_sum order)
// and writes only the new base state (read 2 MiB, write 2 MiB). The fold is
// lazy: it runs inside the next round's graph, with no extra sync.
// Values are bit-identical to the stacked kernel's state at position keep-1
// for every keep; `Qwen4ExpGDNDeferred.selfCheck` proves it on the model's own
// GDN parameters at load time (all keep, S = 2...8, both state-load kernels)
// and any ordinary mismatch keeps the stacked path. Short vector windows
// also probe a packed alternative against each verified stock launch.
// Kill: DARKBLOOM_QWEN4_GDN_DEFERRED_STATE=0 (judge sets nothing: default on).

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpGDNDeferred {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_DEFERRED_STATE"
    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    private static let lock = NSLock()
    private struct ReplayKey: Equatable {
        let hk: Int
        let hv: Int
        let channels: Int
        let rps: Int
        let device = Device.defaultDevice()
    }

    // Publish only decisions. A keep of zero means the ordinary window.
    private struct Selection {
        let key: ReplayKey
        let replay: Bool
        let packed: [Int: Set<Int>]
        /// Two four-row windows may take one step launch (`pairStep`).
        let pair: Bool
    }

    nonisolated(unsafe) private static var selection: Selection?
    static var verified: Bool { lock.withLock { selection != nil } }
    static var fusedReplayVerified: Bool { lock.withLock { selection?.replay == true } }
    static var pairVerified: Bool { lock.withLock { selection?.pair == true } }
    static var packedCount: Int {
        lock.withLock { selection?.packed.values.reduce(0) { $0 + $1.count } ?? 0 }
    }

    fileprivate static func options(hk: Int, hv: Int, channels: Int, steps: Int)
        -> (replay: Bool, packed: Set<Int>)
    {
        let key = ReplayKey(hk: hk, hv: hv, channels: channels,
            rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup)
        return lock.withLock {
            guard let selection, selection.key == key else { return (false, []) }
            return (selection.replay && (2 ... 8).contains(steps), selection.packed[steps] ?? [])
        }
    }

    /// Kill: `DARKBLOOM_QWEN4_GDN_FUSED_REPLAY=0`.
    static let fusedReplayEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FUSED_REPLAY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// A strict prefix's fold is built only if the next window reads it (its step
    /// normally replays the prefix in registers). Kill: `DARKBLOOM_QWEN4_GDN_LAZY_FOLD=0`.
    static let lazyFold: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_LAZY_FOLD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Maximum cumulative previous accepted steps replayed in registers inside
    /// `stepWithPrevReplay` before materializing a standalone `fold` flush.
    static let maxFusedReplayKeep = 6

    /// One mode for every recurrent layer of a verify transaction.
    static func active(positions: Int) -> Bool {
        enabledByEnvironment && verified && positions >= 2 && supports(positions: positions)
    }

    // MARK: kernels

    struct Step {
        let normed: MLXArray
        /// [1, S, 3, C]
        let convStack: MLXArray
        /// [1, HV, 128, 128] fp32: the state after the last position.
        let stateFinal: MLXArray
        /// [1, P+S, 3, HV, 128] bf16: q (scaled), k, v after conv/SiLU/L2.
        /// P is zero unless the previous accepted prefix was prepended.
        let tape: MLXArray
        /// [1, P+S, HV, 2] fp32: decay, beta.
        let tapeGB: MLXArray
        /// Lazy seam state from a paired 8-step launch: skip from eager roots.
        var deferFinalSSM: Bool = false
        /// Paired 8-step window B folds strict prefixes directly from step-0 `base + tape8`.
        var pairBase: (base: MLXArray, tape8: MLXArray, tapeGB8: MLXArray)? = nil

        var outputs: [MLXArray] { [normed, convStack, stateFinal, tape, tapeGB] }
    }

    static func deferredSource(vec: Bool) -> String? {
        var out =
            vec
            ? Qwen4ExpGDNFusedStep.vecStateSource(Qwen4ExpGDNFusedStep.source, rows: false)
            : Qwen4ExpGDNFusedStep.source
        let declKey = "device float* o_state = state_stack"
        guard out.components(separatedBy: declKey).count == 2,
            let start = out.range(of: declKey),
            let semi = out.range(of: ";", range: start.upperBound ..< out.endIndex)
        else { return nil }
        out.replaceSubrange(
            start.lowerBound ..< semi.upperBound,
            with: "device float* o_state = state_final + (size_t(bb) * HV + hv) * D * D "
                + "+ size_t(dv_idx) * D;\n              if (s == S - 1)")
        let anchor = "const uint dk_idx = lane;"
        guard out.components(separatedBy: anchor).count == 2 else { return nil }
        let tape = """
            {
              // Deferred state: the per-position recurrence inputs, for the fold.
              const uint tid = sg * 32u + lane;
              for (uint e = tid; e < uint(S * D); e += 32u * NSG) {
                const uint s_ = e / uint(D);
                const uint d_ = e % uint(D);
                const size_t o = (size_t(bb) * S + s_) * 3 * HV * D + size_t(hv) * D + d_;
                tape[o] = tq[e];
                tape[o + size_t(HV) * D] = tk[e];
                tape[o + 2 * size_t(HV) * D] = tv[e];
              }
              if (tid < uint(S)) {
                const size_t o = ((size_t(bb) * S + tid) * HV + hv) * 2;
                tape_gb[o] = tg_g[tid];
                tape_gb[o + 1] = tg_beta[tid];
              }
            }

            """
        out = out.replacingOccurrences(of: anchor, with: tape + anchor)
        return out
    }

    private static func makeStepKernel(
        vec: Bool, replay: Bool = false, packed: Bool = false, carry: Bool = false
    ) -> MLXFast.MLXFastKernel? {
        let source = packed
            ? Qwen4ExpGDNPackedWindow.source(carry: carry) : deferredSource(vec: vec)
        guard let source,
            var src = replay ? deferredReplaySource(source, packed: packed) : source
        else { return nil }
        if packed { src = Qwen4ExpGDNPackedWindow.laneSummed(src) }
        let suffix = packed ? (carry ? "_packed_prefix" : "_packed") : (vec ? "_vec" : "")
        return MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_deferred" + (replay ? "_replay" : "") + suffix,
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps",
            ] + (replay ? ["prev_tape", "prev_gb"] : [])
                + (replay && packed ? ["PREV_KEEP"] : []),
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb"],
            source: src,
            header: packed ? Qwen4ExpGDNPackedWindow.header : Qwen4ExpGDNFusedStep.header,
            ensureRowContiguous: false)
    }

    private static let stepKernel = makeStepKernel(vec: false)
    private static let stepKernelVec = makeStepKernel(vec: true)
    private static let stepKernelPacked = makeStepKernel(vec: true, packed: true)
    private static let stepReplayKernel = makeStepKernel(vec: false, replay: true)
    private static let stepReplayKernelVec = makeStepKernel(vec: true, replay: true)
    private static let stepReplayKernelPacked = makeStepKernel(vec: true, replay: true, packed: true)
    private static let stepReplayKernelPrefix = makeStepKernel(
        vec: true, replay: true, packed: true, carry: true)

    private struct StepLaunchKey: Hashable {
        let kernel: ObjectIdentifier
        let keyHeads: Int
        let valueHeads: Int
        let channels: Int
        let steps: Int
        let rowsPerSimdgroup: Int
        let prevKeep: Int
    }

    private struct FoldLaunchKey: Hashable {
        let kernel: ObjectIdentifier
        let valueHeads: Int
        let rowsPerSimdgroup: Int
        let keep: Int
    }

    // 14 ordinary and 42 replay descriptors, plus 21 packed probes.
    // Leave room for both ordinary kernels at widths 9 through 16.
    private static let stepLaunchCacheLimit = 96
    private static let foldLaunchCacheLimit = 64
    private static let launchCacheLock = NSLock()
    nonisolated(unsafe) private static var stepLaunchCache:
        [StepLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var foldLaunchCache:
        [FoldLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]

    private static func cachedStepLaunch(
        for key: StepLaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = stepLaunchCache[key] { return cached }
            let launch = build()
            if stepLaunchCache.count < stepLaunchCacheLimit {
                stepLaunchCache[key] = launch
            }
            return launch
        }
    }

    private static func cachedFoldLaunch(
        for key: FoldLaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        launchCacheLock.withLock {
            if let cached = foldLaunchCache[key] { return cached }
            let launch = build()
            if foldLaunchCache.count < foldLaunchCacheLimit {
                foldLaunchCache[key] = launch
            }
            return launch
        }
    }

    static func deferredReplaySource(_ source: String, packed: Bool) -> String? {
        let anchor = packed
            ? "threadgroup_barrier(mem_flags::mem_threadgroup); // inputs ready"
            : "for (int s = 0; s < S; ++s) {"
        guard source.components(separatedBy: anchor).count == 2 else { return nil }
        let row = packed ? "sg * RPS + uint(r)" : "sg + NSG * uint(r)"
        let replayLoop = """
            // Fused previous-round prefix replay in registers (eliminates
            // standalone fold DRAM write + reload on partial-acceptance rounds).
            for (int ps = 0; ps < PREV_KEEP; ++ps) {
              const float g_v = prev_gb[(size_t(ps) * HV + hv) * 2];
              const float beta_v = prev_gb[(size_t(ps) * HV + hv) * 2 + 1];
              const device T* k_ = prev_tape + ((size_t(ps) * 3 + 1) * HV + hv) * D;
              const device T* v_ = prev_tape + ((size_t(ps) * 3 + 2) * HV + hv) * D;
              const device T* keys = k_ + 4 * dk_idx;
              T k_reg[4];
              if ((reinterpret_cast<ulong>(keys) & 7ul) == 0) {
                const metal::vec<T, 4> kv = *(const device metal::vec<T, 4>*)keys;
                for (int i = 0; i < 4; ++i) k_reg[i] = kv[i];
              } else {
                for (int i = 0; i < 4; ++i) k_reg[i] = keys[i];
              }
              float kv_mem[RPS];
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = 0.0f;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  float kv_compensation = 0.0f;
                  for (int i = 0; i < n_per_t; ++i) {
                    state[r][i] = state[r][i] * g_v;
                    auto product = state[r][i] * k_reg[i];
                    auto corrected = product - kv_compensation;
                    auto next_sum = kv_mem[r] + corrected;
                    kv_compensation = (next_sum - kv_mem[r]) - corrected;
                    kv_mem[r] = next_sum;
                  }
                }
              }
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = simd_sum(kv_mem[r]);
              }
              for (int r = 0; r < RPS; ++r) {
                const uint dv_idx = \(row);
                auto delta = (v_[dv_idx] - kv_mem[r]) * beta_v;
                for (int i = 0; i < n_per_t; ++i) {
                  state[r][i] = state[r][i] + k_reg[i] * delta;
                }
              }
            }
            """
        return source.replacingOccurrences(of: anchor, with: replayLoop + "\n" + anchor)
    }

    // A runtime scalar lets the packed replay share one pipeline across
    // keeps of the same width and carry mode. The launch still keys on keep
    // because a prepended tape changes the bound output shapes.
    nonisolated(unsafe) private static let keepScalars = (1 ... maxFusedReplayKeep).map {
        MLXArray(Int32($0))
    }

    /// B == 1 verify window fusing a previous partial-acceptance prefix replay
    /// directly in registers before stepping the new window; nil where not covered.
    static func stepWithPrevReplay(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, baseSSM: MLXArray,
        prevTape: MLXArray, prevTapeGB: MLXArray, prevKeep: Int,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int, vec: Bool,
        packed: Bool = false
    ) -> Step? {
        guard prevKeep >= 1, prevKeep <= maxFusedReplayKeep,
            qkv.ndim == 3, qkv.dim(0) == 1, convState.ndim == 3,
            convState.dtype == .bfloat16, convState.dim(0) == 1,
            convState.dim(2) == qkv.dim(2), convState.dim(1) == 3,
            baseSSM.shape == [1, valueHeads, 128, 128], baseSSM.dtype == .float32,
            prevTape.ndim == 5, prevTape.dim(0) == 1, prevTape.dim(1) >= prevKeep,
            prevTape.dim(2) == 3, prevTape.dim(3) == valueHeads, prevTape.dim(4) == 128,
            prevTape.dtype == .bfloat16,
            prevTapeGB.ndim == 4, prevTapeGB.dim(0) == 1, prevTapeGB.dim(1) >= prevKeep,
            prevTapeGB.dim(2) == valueHeads, prevTapeGB.dim(3) == 2,
            prevTapeGB.dtype == .float32,
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: convWeight, aLog: aLog,
                dtBias: dtBias, qScale: qScale, normWeight: normWeight,
                keyHeads: keyHeads, valueHeads: valueHeads)
        else { return nil }
        let steps = qkv.dim(1)
        let channels = qkv.dim(2)
        let rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        let usePacked = packed && vec && (2 ... 4).contains(steps)
            && Qwen4ExpGDNPackedWindow.covers(hk: keyHeads, hv: valueHeads, rps: rps)
        let carry = usePacked && Qwen4ExpGDNPackedWindow.canCarry(steps: steps, previous: prevKeep)
        let tapeSteps = steps + (carry ? prevKeep : 0)
        guard let kernel = usePacked
            ? (carry ? stepReplayKernelPrefix : stepReplayKernelPacked)
            : (vec ? stepReplayKernelVec : stepReplayKernel)
        else { return nil }
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        let launch = cachedStepLaunch(
            for: StepLaunchKey(
                kernel: ObjectIdentifier(kernel),
                keyHeads: keyHeads,
                valueHeads: valueHeads,
                channels: channels,
                steps: steps,
                rowsPerSimdgroup: rps, prevKeep: prevKeep)
        ) {
            var args: [(String, any KernelTemplateArg)] = [
                ("T", MLX.DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads),
                ("C", channels), ("S", steps), ("RPS", rps),
            ]
            if !usePacked { args.append(("PREV_KEEP", prevKeep)) }
            // Same SIMD indices. A flat group permits the Metal backend's
            // required-thread-count retry for high register pressure.
            return kernel.prepare(
                template: args,
                grid: usePacked ? (1024, 1, valueHeads) : (32, 128 / rps, valueHeads),
                threadGroup: usePacked ? (1024, 1, 1) : (32, 128 / rps, 1),
                outputShapes: [
                    [1, steps, valueHeads, 128], [1, steps, 3, channels],
                    [1, valueHeads, 128, 128], [1, tapeSteps, 3, valueHeads, 128],
                    [1, tapeSteps, valueHeads, 2],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32])
        }
        var inputs = [
            qkv, z, a, b, convState, convWeight, baseSSM, aLog, dtBias, qScale.reshaped([1]),
            normWeight, epsilon, contiguous(prevTape), contiguous(prevTapeGB),
        ]
        if usePacked { inputs.append(keepScalars[prevKeep - 1]) }
        let o = launch(inputs)
        guard o.count == 5 else { return nil }
        return Step(
            normed: o[0], convStack: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4])
    }

    /// B == 1 verify window with the deferred state; nil where not covered.
    static func step(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, ssm: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int, vec: Bool,
        packed: Bool = false
    ) -> Step? {
        guard qkv.ndim == 3, qkv.dim(0) == 1, convState.ndim == 3,
            convState.dtype == .bfloat16, convState.dim(0) == 1,
            convState.dim(2) == qkv.dim(2), convState.dim(1) == 3,
            ssm.ndim == 4, ssm.dim(0) == 1, ssm.dim(1) == valueHeads,
            ssm.dim(2) == 128, ssm.dim(3) == 128, ssm.dtype == .float32,
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: convWeight, aLog: aLog,
                dtBias: dtBias, qScale: qScale, normWeight: normWeight,
                keyHeads: keyHeads, valueHeads: valueHeads)
        else { return nil }
        let steps = qkv.dim(1)
        let channels = qkv.dim(2)
        let rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        let usePacked = packed && vec && (2 ... 4).contains(steps)
            && Qwen4ExpGDNPackedWindow.covers(hk: keyHeads, hv: valueHeads, rps: rps)
        guard let kernel = usePacked ? stepKernelPacked : (vec ? stepKernelVec : stepKernel)
        else { return nil }
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        let launch = cachedStepLaunch(
            for: StepLaunchKey(
                kernel: ObjectIdentifier(kernel),
                keyHeads: keyHeads,
                valueHeads: valueHeads,
                channels: channels,
                steps: steps,
                rowsPerSimdgroup: rps, prevKeep: 0)
        ) {
            kernel.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads),
                    ("C", channels), ("S", steps), ("RPS", rps),
                ],
                grid: usePacked ? (1024, 1, valueHeads) : (32, 128 / rps, valueHeads),
                threadGroup: usePacked ? (1024, 1, 1) : (32, 128 / rps, 1),
                outputShapes: [
                    [1, steps, valueHeads, 128], [1, steps, 3, channels],
                    [1, valueHeads, 128, 128], [1, steps, 3, valueHeads, 128],
                    [1, steps, valueHeads, 2],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32])
        }
        let o = launch([
            qkv, z, a, b, convState, convWeight, ssm, aLog, dtBias, qScale.reshaped([1]),
            normWeight, epsilon,
        ])
        guard o.count == 5 else { return nil }
        return Step(
            normed: o[0], convStack: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4])
    }

    private static let foldKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_replay_fold",
        inputNames: ["base", "tape", "gb"],
        outputNames: ["o"],
        source: """
            constexpr int D = 128;
            constexpr int n_per_t = D / 32;
            constexpr uint NSG = uint(D / RPS);
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint hv = threadgroup_position_in_grid.z;
            const uint dk_idx = lane;
            float state[RPS][n_per_t];
            for (int r = 0; r < RPS; ++r) {
              const uint dv_row = sg + NSG * uint(r);
              for (int i = 0; i < n_per_t; ++i) {
                state[r][i] = base[(size_t(hv) * D + dv_row) * D + n_per_t * dk_idx + i];
              }
            }
            for (int s = 0; s < KEEP; ++s) {
              const float g_v = gb[(size_t(s) * HV + hv) * 2];
              const float beta_v = gb[(size_t(s) * HV + hv) * 2 + 1];
              const device T* k_ = tape + ((size_t(s) * 3 + 1) * HV + hv) * D;
              const device T* v_ = tape + ((size_t(s) * 3 + 2) * HV + hv) * D;
              float kv_mem[RPS];
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = 0.0f;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  float kv_compensation = 0.0f;
                  for (int i = 0; i < n_per_t; ++i) {
                    auto s_idx = n_per_t * dk_idx + i;
                    state[r][i] = state[r][i] * g_v;
                    auto product = state[r][i] * k_[s_idx];
                    auto corrected = product - kv_compensation;
                    auto next_sum = kv_mem[r] + corrected;
                    kv_compensation = (next_sum - kv_mem[r]) - corrected;
                    kv_mem[r] = next_sum;
                  }
                }
              }
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = simd_sum(kv_mem[r]);
              }
              for (int r = 0; r < RPS; ++r) {
                const uint dv_idx = sg + NSG * uint(r);
                auto delta = (v_[dv_idx] - kv_mem[r]) * beta_v;
                for (int i = 0; i < n_per_t; ++i) {
                  auto s_idx = n_per_t * dk_idx + i;
                  state[r][i] = state[r][i] + k_[s_idx] * delta;
                }
              }
            }
            for (int r = 0; r < RPS; ++r) {
              const uint dv_row = sg + NSG * uint(r);
              for (int i = 0; i < n_per_t; ++i) {
                o[(size_t(hv) * D + dv_row) * D + n_per_t * dk_idx + i] = state[r][i];
              }
            }
            """,
        ensureRowContiguous: true)

    /// Kill: `DARKBLOOM_QWEN4_GDN_FOLD_VEC=0`.
    static let foldVecEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FOLD_VEC"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Tuning: `DARKBLOOM_QWEN4_GDN_FOLD_RPS=4|8` (default `8`).
    static let foldRPS: Int = {
        if let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FOLD_RPS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let v = Int(raw), v == 4 || v == 8
        {
            return v
        }
        return 8
    }()

    private static let foldVecKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_replay_fold_vec",
        inputNames: ["base", "tape", "gb"],
        outputNames: ["o"],
        source: """
            constexpr int D = 128;
            constexpr int n_per_t = D / 32;
            constexpr uint NSG = uint(D / RPS);
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint hv = threadgroup_position_in_grid.z;
            const uint dk_idx = lane;
            float state[RPS][n_per_t];
            for (int r = 0; r < RPS; ++r) {
              const uint dv_row = sg + NSG * uint(r);
              const device float* row = base + (size_t(hv) * D + dv_row) * D + 4 * dk_idx;
              if ((reinterpret_cast<ulong>(row) & 15ul) == 0) {
                const float4 sv = *(const device float4*)row;
                for (int i = 0; i < 4; ++i) state[r][i] = sv[i];
              } else {
                for (int i = 0; i < 4; ++i) state[r][i] = row[i];
              }
            }
            for (int s = 0; s < KEEP; ++s) {
              const float g_v = gb[(size_t(s) * HV + hv) * 2];
              const float beta_v = gb[(size_t(s) * HV + hv) * 2 + 1];
              const device T* k_ = tape + ((size_t(s) * 3 + 1) * HV + hv) * D;
              const device T* v_ = tape + ((size_t(s) * 3 + 2) * HV + hv) * D;
              const device T* keys = k_ + 4 * dk_idx;
              T k_reg[4];
              if ((reinterpret_cast<ulong>(keys) & 7ul) == 0) {
                const metal::vec<T, 4> kv = *(const device metal::vec<T, 4>*)keys;
                for (int i = 0; i < 4; ++i) k_reg[i] = kv[i];
              } else {
                for (int i = 0; i < 4; ++i) k_reg[i] = keys[i];
              }
              float kv_mem[RPS];
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = 0.0f;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  float kv_compensation = 0.0f;
                  for (int i = 0; i < n_per_t; ++i) {
                    state[r][i] = state[r][i] * g_v;
                    auto product = state[r][i] * k_reg[i];
                    auto corrected = product - kv_compensation;
                    auto next_sum = kv_mem[r] + corrected;
                    kv_compensation = (next_sum - kv_mem[r]) - corrected;
                    kv_mem[r] = next_sum;
                  }
                }
              }
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = simd_sum(kv_mem[r]);
              }
              for (int r = 0; r < RPS; ++r) {
                const uint dv_idx = sg + NSG * uint(r);
                auto delta = (v_[dv_idx] - kv_mem[r]) * beta_v;
                for (int i = 0; i < n_per_t; ++i) {
                  state[r][i] = state[r][i] + k_reg[i] * delta;
                }
              }
            }
            for (int r = 0; r < RPS; ++r) {
              const uint dv_row = sg + NSG * uint(r);
              device float* dst = o + (size_t(hv) * D + dv_row) * D + 4 * dk_idx;
              if ((reinterpret_cast<ulong>(dst) & 15ul) == 0) {
                *(device float4*)dst = float4(state[r][0], state[r][1], state[r][2], state[r][3]);
              } else {
                for (int i = 0; i < 4; ++i) dst[i] = state[r][i];
              }
            }
            """,
        ensureRowContiguous: true)

    /// The state after the first `keep` window positions, from the base state
    /// the window started from.
    static func fold(
        base: MLXArray, tape: MLXArray, tapeGB: MLXArray, keep: Int, valueHeads: Int
    ) -> MLXArray {
        let rps = foldRPS
        let k = foldVecEnabled ? foldVecKernel : foldKernel
        let launch = cachedFoldLaunch(
            for: FoldLaunchKey(
                kernel: ObjectIdentifier(k), valueHeads: valueHeads,
                rowsPerSimdgroup: rps, keep: keep)
        ) {
            k.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HV", valueHeads), ("RPS", rps), ("KEEP", keep),
                ],
                grid: (32, 128 / rps, valueHeads),
                threadGroup: (32, 128 / rps, 1),
                outputShapes: [[1, valueHeads, 128, 128]],
                outputDTypes: [.float32])
        }
        return launch([base.reshaped(valueHeads, 128, 128), tape, tapeGB])[0]
    }

    // MARK: two windows in one launch

    /// Kill: `DARKBLOOM_QWEN4_MTP_PAIR_STEP=0` keeps one step launch a window.
    static let pairEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MTP_PAIR_STEP")

    struct PairStep {
        /// [1, 8, HV, 128]: both windows' gated outputs, contiguous.
        let normed: MLXArray
        /// [8 * HV * 16] float32: exact 8-element lane sums matching VerifyTile8.
        let normedSums: MLXArray
        let first: Step
        let second: Step
    }

    private static let pairKernel: MLXFast.MLXFastKernel? = {
        guard let source = Qwen4ExpGDNPackedWindow.pairSource() else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_deferred_pair",
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps",
            ],
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb", "y_sums"],
            source: source, header: Qwen4ExpGDNPackedWindow.header,
            ensureRowContiguous: false)
    }()

    /// Eight rows as two four-row windows: only `state_final` (after step 8)
    /// is written to DRAM; `first.stateFinal` is a lazy `fold(keep: 4)` graph
    /// skipped from eager roots (`deferFinalSSM = true`).
    static func pairStep(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray
    ) -> PairStep? {
        let hk = gdn.numKHeads
        let hv = gdn.numVHeads
        let channels = gdn.convDim
        let rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        let qScale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        guard pairEnabled, let kernel = pairKernel,
            Qwen4ExpGDNPackedWindow.covers(hk: hk, hv: hv, rps: rps),
            qkv.shape == [1, 8, channels],
            convState.shape == [1, 3, channels], convState.dtype == .bfloat16,
            ssm.shape == [1, hv, 128, 128], ssm.dtype == .float32,
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: gdn.conv1d.weight, aLog: gdn.aLog,
                dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight,
                keyHeads: hk, valueHeads: hv)
        else { return nil }
        let launch = cachedStepLaunch(
            for: StepLaunchKey(
                kernel: ObjectIdentifier(kernel), keyHeads: hk, valueHeads: hv,
                channels: channels, steps: 8, rowsPerSimdgroup: rps, prevKeep: 0)
        ) {
            kernel.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HK", hk), ("HV", hv),
                    ("C", channels), ("S", 8), ("RPS", rps),
                ],
                grid: (1024, 1, hv), threadGroup: (1024, 1, 1),
                outputShapes: [
                    [1, 8, hv, 128], [1, 8, 3, channels], [1, hv, 128, 128],
                    [1, 8, 3, hv, 128], [1, 8, hv, 2], [8 * hv * 16],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .float32])
        }
        let o: [MLXArray]
        if let ds = Qwen4ExpGDNDeferred.runDVSplit(rows: 8, gdn, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssm) {
            o = ds
        } else {
            o = launch([
                qkv, z, a, b, convState, gdn.conv1d.weight, ssm, gdn.aLog, gdn.dtBias,
                qScale.reshaped([1]), gdn.norm.weight,
                ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps),
            ])
        }
        guard o.count == 6 else { return nil }
        let tapeA = o[3][0..., 0 ..< 4]
        let tapeGBA = o[4][0..., 0 ..< 4]
        let lazyMid = fold(base: ssm, tape: tapeA, tapeGB: tapeGBA, keep: 4, valueHeads: hv)
        let first = Step(
            normed: o[0][0..., 0 ..< 4], convStack: o[1][0..., 0 ..< 4], stateFinal: lazyMid,
            tape: tapeA, tapeGB: tapeGBA, deferFinalSSM: true)
        let second = Step(
            normed: o[0][0..., 4 ..< 8], convStack: o[1][0..., 4 ..< 8], stateFinal: o[2],
            tape: o[3][0..., 4 ..< 8], tapeGB: o[4][0..., 4 ..< 8],
            pairBase: (ssm, o[3], o[4]))
        return PairStep(normed: o[0], normedSums: o[5], first: first, second: second)
    }

    /// Every output of `pairStep`, bit for bit, against two ordinary four-row
    /// launches on this model's own parameters: the projection laid out as
    /// `projectInputs` returns it, three input and state scales.
    private static func pairSelfCheck(_ gdn: Qwen35GatedDeltaNet) -> Bool {
        let hv = gdn.numVHeads
        let channels = gdn.convDim
        let qScale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        return (try? withError { error -> Bool in
            let scales: [(input: Float, state: Float)] = [(1, 0.1), (4, 1), (0.05, 0)]
            for (i, scale) in scales.enumerated() {
                func rnd(_ shape: [Int], _ k: Int, _ factor: Float) -> MLXArray {
                    let key: MLXArray = MLXRandom.key(UInt64(0x5053_0000 + i * 16 + k))
                    let noise: MLXArray = MLXRandom.normal(shape, key: key)
                    return noise * factor
                }
                let end = channels + hv * 128
                let projection = rnd([1, 8, end + 2 * hv], 1, scale.input).asType(.bfloat16)
                let conv = rnd([1, 3, channels], 2, scale.input).asType(.bfloat16)
                let state = rnd([1, hv, 128, 128], 3, scale.state).asType(.float32)
                try checkedEval([projection, conv, state])
                let qkv = projection[0..., 0..., 0 ..< channels]
                let z = projection[0..., 0..., channels ..< end].reshaped(1, 8, hv, 128)
                let b = projection[0..., 0..., end ..< (end + hv)]
                let a = projection[0..., 0..., (end + hv) ..< (end + 2 * hv)]
                func single(_ rows: Range<Int>, _ conv: MLXArray, _ state: MLXArray) -> Step? {
                    step(
                        qkv: qkv[0..., rows], z: z[0..., rows], a: a[0..., rows],
                        b: b[0..., rows], convState: conv, convWeight: gdn.conv1d.weight,
                        ssm: state, aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                        normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                        keyHeads: gdn.numKHeads, valueHeads: hv, vec: true)
                }
                guard let first = single(0 ..< 4, conv, state),
                    let second = single(
                        4 ..< 8, first.convStack.reshaped(4, 3, channels)[3 ..< 4],
                        first.stateFinal),
                    let pair = pairStep(
                        gdn, qkv: qkv, z: z, a: a, b: b, convState: conv, ssm: state)
                else { return false }
                try error.check()
                var expected = first.outputs + second.outputs
                var actual = pair.first.outputs + pair.second.outputs
                if let refSums = Qwen4ExpVerifyTile8.referenceLaneSums(
                    pair.normed.reshaped(1, 8, -1))
                {
                    expected.append(refSums)
                    actual.append(pair.normedSums)
                } else {
                    return false
                }
                if let pb = pair.second.pairBase {
                    for keep in 1 ... 3 {
                        expected.append(
                            fold(base: first.stateFinal, tape: second.tape,
                                tapeGB: second.tapeGB, keep: keep, valueHeads: hv))
                        actual.append(
                            fold(base: pb.base, tape: pb.tape8,
                                tapeGB: pb.tapeGB8, keep: 4 + keep, valueHeads: hv))
                    }
                }
                guard bitEqual(expected, actual) else { return false }
            }
            return true
        }) ?? false
    }

    // MARK: staging

    private static func bytes(_ arrays: [MLXArray]) -> Int {
        arrays.reduce(0) { $0 + $1.nbytes }
    }

    /// PLE (and any layer holding captured stacks) staged in the replay mode
    /// the GDN layers use: the last position is final, the others a slice.
    static func stageAsReplay(
        _ evaluation: CBv2RecurrentStateEvaluation, modelLayerIndex: Int, positions: Int,
        convStack: MLXArray, ssmStack: MLXArray
    ) throws {
        let all = [convStack, ssmStack]
        let size = bytes(all)
        try evaluation.stagePrefixReplay(
            modelLayerIndex: modelLayerIndex, positions: positions,
            finalConv: convStack[(positions - 1) ..< positions],
            finalSSM: ssmStack[(positions - 1) ..< positions],
            materializedByteCount: size, evaluationRoots: all,
            strictReplayRetainedByteCount: size, strictReplayRetainedRoots: all,
            fullAcceptanceRetainedByteCount: size, fullAcceptanceRetainedRoots: all,
            replay: { keep in
                CBv2RecurrentLayerState(
                    conv: convStack[(keep - 1) ..< keep], ssm: ssmStack[(keep - 1) ..< keep])
            })
    }

    // MARK: load-time self-check

    // Compare every element as an integer word. Schedule the predicates
    // together so a probe needs one GPU wait instead of one per array.
    private static func bitEqual(_ lhs: [MLXArray], _ rhs: [MLXArray]) -> Bool {
        guard !lhs.isEmpty, lhs.count == rhs.count else { return false }
        return (try? withError { error -> Bool in
            var checks = [MLXArray]()
            for (x, y) in zip(lhs, rhs) {
                guard x.shape == y.shape, x.dtype == y.dtype else { return false }
                let word: DType = x.dtype.size == 4 ? .uint32 : .uint16
                checks.append(arrayEqual(x.view(dtype: word), y.view(dtype: word)))
            }
            try error.check()
            try checkedEval(checks)
            return checks.allSatisfy { $0.item(Bool.self) }
        }) ?? false
    }

    // Both timed paths see projectInputs' fused [qkv, z, b, a] strides,
    // the same real weights and three distinct, already computed states.
    private static func preferPacked(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        conv: MLXArray, states: [MLXArray], scale: MLXArray, reference: Step,
        previous: Step? = nil, keep: Int = 0
    ) -> Bool {
        let s = qkv.dim(1), c = qkv.dim(2), hv = gdn.numVHeads
        let carry = Qwen4ExpGDNPackedWindow.canCarry(steps: s, previous: keep)
        return (try? withError { error -> Bool in
            let projection = concatenated([qkv, z.reshaped(1, s, hv * 128), b, a], axis: 2)
            try error.check()
            let end = c + hv * 128
            let qkvView = projection[0..., 0..., 0 ..< c]
            let zView = projection[0..., 0..., c ..< end].reshaped(1, s, hv, 128)
            let bView = projection[0..., 0..., end ..< (end + hv)]
            let aView = projection[0..., 0..., (end + hv) ..< (end + 2 * hv)]
            try error.check()

            func run(_ packed: Bool, _ i: Int) -> Step? {
                guard states.indices.contains(i) else { return nil }
                if let previous {
                    return stepWithPrevReplay(
                        qkv: qkvView, z: zView, a: aView, b: bView, convState: conv,
                        convWeight: gdn.conv1d.weight, baseSSM: states[i],
                        prevTape: previous.tape, prevTapeGB: previous.tapeGB, prevKeep: keep,
                        aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: scale,
                        normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                        keyHeads: gdn.numKHeads, valueHeads: hv, vec: true, packed: packed)
                }
                return step(
                    qkv: qkvView, z: zView, a: aView, b: bView, convState: conv,
                    convWeight: gdn.conv1d.weight, ssm: states[i], aLog: gdn.aLog,
                    dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                    eps: gdn.norm.eps, keyHeads: gdn.numKHeads, valueHeads: hv,
                    vec: true, packed: packed)
            }

            // Release the warm outputs before sampling. The first state
            // also has a reference with separate inputs.
            do {
                var expected = reference.outputs
                var actual = [MLXArray]()
                for i in states.indices {
                    guard let original = run(false, i), let candidate = run(true, i) else { return false }
                    try error.check()
                    if i == 0 { actual += original.outputs }
                    if carry, let previous {
                        expected += [
                            original.normed, original.convStack, original.stateFinal,
                            concatenated([previous.tape[0..., 0 ..< keep], original.tape], axis: 1),
                            concatenated([previous.tapeGB[0..., 0 ..< keep], original.tapeGB], axis: 1),
                        ]
                    } else {
                        expected += original.outputs
                    }
                    actual += candidate.outputs
                }
                try error.check()
                guard bitEqual(expected, actual) else { return false }
            }

            // Full acceptance needs no concatenation. Give stock that cheaper
            // case even when the candidate always pays to prepend the prefix.
            return try Qwen4ExpKernelChoice.preferAlternative(
                "packed GDN width=\(s) keep=\(keep) carry=\(carry)", outputs: 5
            ) { packed, i in
                let result = run(packed, i)
                try error.check()
                return result?.outputs ?? []
            }
        }) ?? false
    }

    /// Compares, on this model's own GDN parameters and random inputs, the
    /// stacked launch against the deferred launch + fold: outputs, conv stack,
    /// the last state and the fold for every keep, S = 2...8, both state-load
    /// kernels. Sets `verified`.
    static func selfCheck(
        _ gdn: Qwen35GatedDeltaNet, vectorState: Bool = true
    ) -> (checked: Int, failed: Int) {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            gdn.qkNormalization == .qwen4L2, gdn.conv1d.bias == nil
        else {
            lock.withLock { selection = nil }
            return (0, 0)
        }
        let hv = gdn.numVHeads
        let hk = gdn.numKHeads
        let channels = gdn.convDim
        let scale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        let key = ReplayKey(hk: hk, hv: hv, channels: channels,
            rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup)
        let probePacked: Bool = {
            guard vectorState, Qwen4ExpGDNPackedWindow.enabled,
                Qwen4ExpGDNPackedWindow.covers(hk: hk, hv: hv, rps: key.rps),
                gdn.headKDim == 128, gdn.headVDim == 128, gdn.convKernelSize == 4,
                Qwen4ExpGDNStackedVerify.isEnabled(), Qwen4ExpGDNFusedStep.isVerifyEnabled,
                Qwen4ExpFusions.isEnabled, case .sigmoid = gdn.norm.gateActivation,
                !(gdn.inProjQKV is HadamardQuantizedLinear)
            else { return false }
            return true
        }()
        var packed = [Int: Set<Int>]()
        var checked = 0
        var failed = 0
        for vec in [false, true] {
            for s in 2 ... 8 {
                let seed = UInt64(100 + s)
                func rnd(_ shape: [Int], _ k: UInt64, _ mul: Float = 1) -> MLXArray {
                    (MLXRandom.normal(shape, key: MLXRandom.key(seed &* 16 &+ k)) * mul)
                }
                let qkv = rnd([1, s, channels], 1).asType(.bfloat16)
                let z = rnd([1, s, hv, 128], 2).asType(.bfloat16)
                let a = rnd([1, s, hv], 3).asType(.bfloat16)
                let b = rnd([1, s, hv], 4).asType(.bfloat16)
                let conv = rnd([1, 3, channels], 5).asType(.bfloat16)
                let base = rnd([1, hv, 128, 128], 6, 0.1).asType(.float32)
                eval(qkv, z, a, b, conv, base)
                let reference = Qwen4ExpGDNVecState.$scope.withValue(vec) {
                    Qwen4ExpGDNFusedStep.apply(
                        qkv: qkv, z: z, a: a, b: b, convState: conv,
                        convWeight: gdn.conv1d.weight, ssm: base, aLog: gdn.aLog,
                        dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                        eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv)
                }
                let deferred = step(
                    qkv: qkv, z: z, a: a, b: b, convState: conv,
                    convWeight: gdn.conv1d.weight, ssm: base, aLog: gdn.aLog,
                    dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                    eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: vec)
                checked += 1
                guard let reference, let deferred else {
                    failed += 1
                    continue
                }
                var folds: [MLXArray] = []
                for keep in 1 ..< s {
                    folds.append(
                        fold(
                            base: base, tape: deferred.tape, tapeGB: deferred.tapeGB, keep: keep,
                            valueHeads: hv))
                }
                let expected = [reference.normed, reference.convStack] + (1 ... s).map { keep in
                    reference.stateStack[0..., (keep - 1) ..< keep].reshaped(1, hv, 128, 128)
                }
                let actual = [deferred.normed, deferred.convStack] + folds + [deferred.stateFinal]
                if !bitEqual(expected, actual) { failed += 1 }
                if probePacked, vec, s <= 4, failed == 0,
                    preferPacked(
                        gdn, qkv: qkv, z: z, a: a, b: b, conv: conv,
                        states: [base, deferred.stateFinal, folds[0]], scale: scale,
                        reference: deferred)
                {
                    packed[s, default: []].insert(0)
                }
            }
        }
        let ordinaryOK = failed == 0 && checked > 0
        var replayOK = ordinaryOK && fusedReplayEnabled
        if replayOK {
            let qkvPrev = (MLXRandom.normal([1, 6, channels], key: MLXRandom.key(7771)))
                .asType(.bfloat16)
            let zPrev = (MLXRandom.normal([1, 6, hv, 128], key: MLXRandom.key(7772)))
                .asType(.bfloat16)
            let aPrev = (MLXRandom.normal([1, 6, hv], key: MLXRandom.key(7773))).asType(.bfloat16)
            let bPrev = (MLXRandom.normal([1, 6, hv], key: MLXRandom.key(7774))).asType(.bfloat16)
            let convPrev = (MLXRandom.normal([1, 3, channels], key: MLXRandom.key(7775)))
                .asType(.bfloat16)
            let basePrev = (MLXRandom.normal([1, hv, 128, 128], key: MLXRandom.key(7776)) * 0.1)
                .asType(.float32)
            eval(qkvPrev, zPrev, aPrev, bPrev, convPrev, basePrev)
            if let prevStep = step(
                qkv: qkvPrev, z: zPrev, a: aPrev, b: bPrev, convState: convPrev,
                convWeight: gdn.conv1d.weight, ssm: basePrev, aLog: gdn.aLog,
                dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: true)
            {
                let chainTape = prevStep.tape
                let chainGB = prevStep.tapeGB
                eval(chainTape, chainGB)
                for s in 2 ... 8 {
                    let qkv2 = (MLXRandom.normal([1, s, channels], key: MLXRandom.key(UInt64(8800 + s))))
                        .asType(.bfloat16)
                    let z2 = (MLXRandom.normal([1, s, hv, 128], key: MLXRandom.key(UInt64(8810 + s))))
                        .asType(.bfloat16)
                    let a2 = (MLXRandom.normal([1, s, hv], key: MLXRandom.key(UInt64(8820 + s))))
                        .asType(.bfloat16)
                    let b2 = (MLXRandom.normal([1, s, hv], key: MLXRandom.key(UInt64(8830 + s))))
                        .asType(.bfloat16)
                    eval(qkv2, z2, a2, b2)
                    for prevKeep in 1 ... maxFusedReplayKeep {
                        let conv2 = prevStep.convStack[0..., (prevKeep - 1) ..< prevKeep]
                            .reshaped(1, 3, channels)
                        let foldedBase = fold(
                            base: basePrev, tape: chainTape, tapeGB: chainGB,
                            keep: prevKeep, valueHeads: hv)
                        guard
                            let refStep = step(
                                qkv: qkv2, z: z2, a: a2, b: b2, convState: conv2,
                                convWeight: gdn.conv1d.weight, ssm: foldedBase, aLog: gdn.aLog,
                                dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                                eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: true),
                            let fusedStep = stepWithPrevReplay(
                                qkv: qkv2, z: z2, a: a2, b: b2, convState: conv2,
                                convWeight: gdn.conv1d.weight, baseSSM: basePrev,
                                prevTape: chainTape, prevTapeGB: chainGB, prevKeep: prevKeep,
                                aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: scale,
                                normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                                keyHeads: hk, valueHeads: hv, vec: true)
                        else {
                            replayOK = false
                            break
                        }
                        if !bitEqual(refStep.outputs, fusedStep.outputs) {
                            replayOK = false
                            break
                        }
                        if probePacked, s <= 4,
                            preferPacked(
                                gdn, qkv: qkv2, z: z2, a: a2, b: b2, conv: conv2,
                                states: [basePrev, foldedBase, fusedStep.stateFinal], scale: scale,
                                reference: refStep, previous: prevStep, keep: prevKeep)
                        {
                            packed[s, default: []].insert(prevKeep)
                        }
                    }
                    if !replayOK { break }
                }
            } else {
                replayOK = false
            }
        }
        if fusedReplayEnabled && !replayOK { packed.removeAll() }
        if ordinaryOK && probePacked {
            prepareSmallDVSplit(gdn, packed: packed, replayOK: replayOK)
        } else {
            smallDVLock.withLock {
                smallDVSelected.removeAll()
                smallDVReplaySelected.removeAll()
            }
        }
        let pairOK = ordinaryOK && probePacked && pairEnabled
            && Qwen4ExpCopyPrefix.adjacentLayers > 0 && pairSelfCheck(gdn)
        if pairOK, let pk = pairKernel {
            let hk = gdn.numKHeads, hv = gdn.numVHeads, ch = gdn.convDim, rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
            let qS = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
            let pl = cachedStepLaunch(for: StepLaunchKey(kernel: ObjectIdentifier(pk), keyHeads: hk, valueHeads: hv, channels: ch, steps: 8, rowsPerSimdgroup: rps, prevKeep: 0)) {
                pk.prepare(template: [("T", MLX.DType.bfloat16), ("HK", hk), ("HV", hv), ("C", ch), ("S", 8), ("RPS", rps)],
                    grid: (1024, 1, hv), threadGroup: (1024, 1, 1),
                    outputShapes: [[1, 8, hv, 128], [1, 8, 3, ch], [1, hv, 128, 128], [1, 8, 3, hv, 128], [1, 8, hv, 2], [8 * hv * 16]],
                    outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .float32])
            }
            prepareDVSplit(rows: 8, gdn) { qkv, z, a, b, cv, ssm in
                let r = pl([qkv, z, a, b, cv, gdn.conv1d.weight, ssm, gdn.aLog, gdn.dtBias,
                            qS.reshaped([1]), gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)])
                return r.count == 6 ? r : nil
            }
        }
        lock.withLock {
            selection = ordinaryOK
                ? Selection(key: key, replay: replayOK, packed: packed, pair: pairOK) : nil
        }
        return (checked, failed)
    }
}

extension Qwen4ExpTextModel {
    /// The deferred GDN state's load-time self-check (one GDN layer's
    /// parameters cover every layer's shapes).
    func prepareGDNDeferredSelfCheck() {
        guard Qwen4ExpGDNDeferred.enabledByEnvironment,
            let layer = model.layers.first(where: { $0.linearAttn != nil }),
            let gdn = layer.linearAttn
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = Qwen4ExpGDNDeferred.selfCheck(gdn, vectorState: layer.vecGDNState)
        if !CBv2CopiedWide.widths.isEmpty {
            Qwen4ExpGDNDeferred.prepareWide(gdn, vectorState: layer.vecGDNState)
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-gdn-deferred] load-time self-check: \(result.checked) probes, "
            + "\(result.checked - result.failed) ok, \(result.failed) mismatched "
            + "replay=\(Qwen4ExpGDNDeferred.fusedReplayVerified), "
            + "packed=\(Qwen4ExpGDNDeferred.packedCount), "
            + "pair=\(Qwen4ExpGDNDeferred.pairVerified), "
            + "(any ordinary mismatch keeps the stacked path), active=\(Qwen4ExpGDNDeferred.verified), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}

extension Qwen35GatedDeltaNet {
    typealias PairedProjection = (qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray)

    /// Each window's input projection, and both as the one array they share.
    func pairedInputs(_ first: MLXArray, _ second: MLXArray)
        -> (PairedProjection, PairedProjection, both: PairedProjection)?
    {
        guard qwen4Tile, hasFusedInputProjection, convDim == 8192,
            valueDim == 4096, numVHeads == 32, headVDim == 128,
            first.shape == [1, 4, 2048], second.shape == first.shape,
            first.dtype == .bfloat16, second.dtype == first.dtype,
            let launch = Qwen4ExpVerifyTile8.window?.pairedInput
        else { return nil }
        // With the two-input launch this join only names the call. It is
        // never evaluated.
        let joined = concatenated([first, second], axis: 1)
        let ticket = Qwen4ExpVerifyTile8.PairTicket(
            joined, launch, split: Qwen4ExpVerifyTile8.window?.pairedInputSplit,
            parts: (first, second))
        let p = Qwen4ExpVerifyTile8.$pair.withValue(ticket) {
            projectInputs(joined, B: 1, S: 8)
        }
        guard ticket.used else { return nil }
        func slice(_ rows: Range<Int>) -> PairedProjection {
            (p.qkv[0..., rows, 0...], p.z[0..., rows, 0..., 0...],
             p.b[0..., rows, 0...], p.a[0..., rows, 0...])
        }
        let left = slice(0 ..< 4)
        let right = slice(4 ..< 8)
        if Qwen4ExpCopyPrefix.checkEnabled {
            // Validate both *live* inputs, including the current target.
            for (x, got) in [(first, left), (second, right)] {
                let ref = projectInputs(x, B: 1, S: 4)
                let checks = zip([got.qkv, got.z, got.b, got.a], [ref.qkv, ref.z, ref.b, ref.a])
                    .map { all($0.0.view(dtype: .uint16) .== $0.1.view(dtype: .uint16)) }
                eval(checks)
                precondition(checks.allSatisfy { $0.item(Bool.self) }, "paired GDN input mismatch")
            }
        }
        return (left, right, both: p)
    }

    /// Both windows' recurrent steps in one launch, from the state the first
    /// window starts with; nil where that state still has a replay pending or
    /// the launch was not verified at load.
    func qwen4PairStep(
        _ projected: PairedProjection, modelLayerIndex: Int,
        recurrentState: CBv2RecurrentStateEvaluation
    ) -> Qwen4ExpGDNDeferred.PairStep? {
        guard Qwen4ExpGDNDeferred.pairVerified, Qwen4ExpGDNVecState.scope,
            qkNormalization == .qwen4L2,
            let state = recurrentState.inputState(modelLayerIndex: modelLayerIndex),
            state.pendingReplay == nil, let conv = state.conv, let ssm = state.ssm
        else { return nil }
        return Qwen4ExpGDNDeferred.pairStep(
            self, qkv: projected.qkv, z: projected.z, a: projected.a, b: projected.b,
            convState: conv, ssm: ssm)
    }

    /// The output projection `qwen4DeferredVerify` ends with.
    func qwen4VerifyOutput(_ normed: MLXArray) -> MLXArray {
        if qwen4NarrowTile,
            let narrow = Qwen4ExpNarrowProjection.apply(outProj, normed, role: .outProjection)
        {
            return narrow
        }
        return Qwen4ExpAffineQMM.apply(outProj, normed, tile: qwen4Tile ? true : nil)
    }

    /// The MTP verify window of one row with the deferred state stack: the
    /// stacked verify launch's values (`cbv2ForwardCaptured`'s fused branch),
    /// staged as a compact prefix replay. nil (nothing staged) where the mode
    /// is not active or the layer is not covered.
    func qwen4DeferredVerify(
        _ inputs: MLXArray, modelLayerIndex: Int,
        recurrentState: [CBv2RecurrentStateEvaluation],
        projected: PairedProjection? = nil,
        computed: Qwen4ExpGDNDeferred.Step? = nil,
        beforeOutput: Bool = false
    ) -> MLXArray? {
        let B = inputs.dim(0)
        let S = inputs.dim(1)
        guard B == 1, recurrentState.count == 1, Qwen4ExpGDNDeferred.active(positions: S),
            qkNormalization == .qwen4L2, Qwen4ExpGDNStackedVerify.isEnabled(),
            Qwen4ExpGDNFusedStep.isVerifyEnabled, Qwen4ExpFusions.isEnabled,
            case .sigmoid = norm.gateActivation, conv1d.bias == nil,
            !(inProjQKV is HadamardQuantizedLinear)
        else { return nil }
        let projectionInput = Qwen4ExpStageRepeat.chained("gdn.vin", inputs) {
            self.projectInputs($0, B: B, S: S).qkv
        }
        let (qkv, z, b, a) = projected ?? projectInputs(projectionInput, B: B, S: S)
        let state = recurrentState[0].inputState(modelLayerIndex: modelLayerIndex)
        let convState =
            state?.conv
            ?? MLXArray.zeros([1, convKernelSize - 1, convDim], dtype: inputs.dtype)
        // Read (and so build) a deferred input state only where it is used.
        let ssmZeros = [1, numVHeads, headVDim, headKDim]
        let ssmOf: () -> MLXArray = { state?.ssm ?? MLXArray.zeros(ssmZeros, dtype: .float32) }
        let qScale = Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k
        let vec = Qwen4ExpGDNVecState.scope
        let options = vec
            ? Qwen4ExpGDNDeferred.options(
                hk: numKHeads, hv: numVHeads, channels: convDim, steps: S)
            : (replay: false, packed: Set<Int>())
        let useFusedReplay = options.replay
        let candidate = useFusedReplay ? state?.pendingReplay : nil
        // `computed` (`qwen4PairStep`) started from this very state.
        var fused = state?.pendingReplay == nil ? computed : nil
        if fused == nil, let pending = candidate {
            if let ds = Qwen4ExpGDNDeferred.smallDVSplitStep(
                qkv: qkv, z: z, a: a, b: b, convState: convState,
                convWeight: conv1d.weight, ssm: pending.base,
                prevTape: pending.tape, prevTapeGB: pending.tapeGB, prevKeep: pending.keep,
                aLog: aLog, dtBias: dtBias, qScale: qScale,
                normWeight: norm.weight, eps: norm.eps,
                keyHeads: numKHeads, valueHeads: numVHeads, vec: vec)
            {
                fused = ds
            }
            func replay(_ packed: Bool) -> Qwen4ExpGDNDeferred.Step? {
                Qwen4ExpGDNDeferred.stepWithPrevReplay(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, baseSSM: pending.base,
                    prevTape: pending.tape, prevTapeGB: pending.tapeGB, prevKeep: pending.keep,
                    aLog: aLog, dtBias: dtBias, qScale: qScale,
                    normWeight: norm.weight, eps: norm.eps, keyHeads: numKHeads,
                    valueHeads: numVHeads, vec: vec, packed: packed)
            }
            if fused == nil, options.packed.contains(pending.keep) { fused = replay(true) }
            if fused == nil { fused = replay(false) }
        }
        // A replay guard miss must use the committed lazy fold for both step and commit.
        let pending = fused == nil ? nil : candidate
        var wideNormedSums: MLXArray? = nil
        if fused == nil, vec, S > 32, Qwen4ExpGDNDeferred.wideVerifiedRows.contains(S),
            let ds = Qwen4ExpGDNDeferred.runDVSplit(
                rows: S, self, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssmOf())
        {
            fused = .init(normed: ds[0], convStack: ds[1], stateFinal: ds[2], tape: ds[3], tapeGB: ds[4])
            wideNormedSums = ds[5]
        }
        if fused == nil, vec, S > 32,
            let sl = Qwen4ExpGDNDeferred.wideStepSliced(
                self, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssmOf())
        {
            let ns = sl.steps.count, vh = numVHeads
            let cs = sl.steps.map { $0.convStack.reshaped(32, convKernelSize - 1, convDim) }
            let fc = cs[ns - 1][31 ..< 32], fs = sl.steps[ns - 1].stateFinal
            let kept = (0 ..< ns).flatMap { [cs[$0], sl.steps[$0].tape, sl.steps[$0].tapeGB] }
            let evRoots = kept + Array(sl.starts.dropFirst()), stRoots = kept + sl.starts + [convState]
            do {
                try recurrentState[0].stagePrefixReplay(
                    modelLayerIndex: modelLayerIndex, positions: S, finalConv: fc, finalSSM: fs,
                    materializedByteCount: ([fs] + evRoots).reduce(0) { $0 + $1.nbytes }, evaluationRoots: evRoots,
                    strictReplayRetainedByteCount: stRoots.reduce(0) { $0 + $1.nbytes },
                    strictReplayRetainedRoots: stRoots, fullAcceptanceRetainedByteCount: fc.nbytes,
                    fullAcceptanceRetainedRoots: [fc], deferFinalSSM: false,
                    replay: { keep in
                        if keep >= S { return CBv2RecurrentLayerState(conv: fc, ssm: fs) }
                        let si = keep / 32, lk = keep % 32
                        let conv = keep == 0 ? convState : (lk > 0 ? cs[si][(lk - 1) ..< lk] : cs[si - 1][31 ..< 32])
                        let nextSSM: () -> MLXArray = {
                            Qwen4ExpGDNDeferred.sliceReplaySSM(starts: sl.starts, steps: sl.steps, keep: keep, valueHeads: vh)
                        }
                        let nr: CBv2RecurrentLayerState.PendingReplay? = keep > 0 && useFusedReplay && keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep
                            ? .init(base: sl.starts[0], tape: sl.steps[0].tape, tapeGB: sl.steps[0].tapeGB, keep: keep) : nil
                        if Qwen4ExpGDNDeferred.lazyFold, let nr {
                            return CBv2RecurrentLayerState(conv: conv, deferredSSM: nextSSM, pendingReplay: nr)
                        }
                        return CBv2RecurrentLayerState(conv: conv, ssm: nextSSM(), pendingReplay: nr)
                    })
            } catch {
                preconditionFailure("Qwen4 deferred GDN sliced replay failed at layer \(modelLayerIndex): \(error)")
            }
            if beforeOutput { return sl.normed.reshaped(B, S, -1) }
            let inp = Qwen4ExpWeightWarm.before(sl.normed.reshaped(B, S, -1), .recurrentOut, weights: [outProj.weight], anchor: qkv)
            if qwen4NarrowTile, let narrow = Qwen4ExpNarrowProjection.apply(outProj, inp, role: .outProjection) { return narrow }
            if let fast = Qwen4ExpWideWindow.applyWideQ8(outProj, inp, plain: true, precomputedSums: sl.normedSums) { return fast }
            return Qwen4ExpAffineQMM.apply(outProj, inp, tile: qwen4Tile ? true : nil)
        }
        if fused == nil, vec,
            let wide = Qwen4ExpGDNDeferred.wideStep(
                self, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssmOf())
        {
            fused = wide.step
            wideNormedSums = wide.normedSums
        }
        if fused == nil, S > 16 { return nil }
        if fused == nil {
            if let ds = Qwen4ExpGDNDeferred.smallDVSplitStep(
                qkv: qkv, z: z, a: a, b: b, convState: convState,
                convWeight: conv1d.weight, ssm: ssmOf(),
                prevTape: nil, prevTapeGB: nil, prevKeep: 0,
                aLog: aLog, dtBias: dtBias, qScale: qScale,
                normWeight: norm.weight, eps: norm.eps,
                keyHeads: numKHeads, valueHeads: numVHeads, vec: vec)
            {
                fused = ds
            }
            func ordinary(_ packed: Bool) -> Qwen4ExpGDNDeferred.Step? {
                Qwen4ExpGDNDeferred.step(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, ssm: ssmOf(), aLog: aLog, dtBias: dtBias,
                    qScale: qScale, normWeight: norm.weight, eps: norm.eps,
                    keyHeads: numKHeads, valueHeads: numVHeads, vec: vec, packed: packed)
            }
            if fused == nil, options.packed.contains(0) { fused = ordinary(true) }
            if fused == nil { fused = ordinary(false) }
        }
        guard let fused else { return nil }
        let convStack = fused.convStack.reshaped(S, convKernelSize - 1, convDim)
        let tape = fused.tape
        let tapeGB = fused.tapeGB
        let carried = pending != nil && tape.dim(1) > S
        let valueHeads = numVHeads
        let pairBase = fused.pairBase
        let deferSSM = fused.deferFinalSSM
        let kept = pairBase.map { [convStack, $0.tape8, $0.tapeGB8] } ?? [convStack, tape, tapeGB]
        let materialized = (deferSSM ? kept : [fused.stateFinal] + kept).reduce(0) {
            $0 + $1.nbytes
        }
        let strictRoots: [MLXArray] =
            if let pending {
                kept + [pending.base, pending.tape, pending.tapeGB]
                    + (state?.ssmUnbuilt == true ? [] : [ssmOf()])
            } else if let pairBase {
                kept + [pairBase.base]
            } else {
                kept + [ssmOf()]
            }
        // A prepended prefix is already charged in the materialized tape.
        let prefixBytes = pending.map {
            !carried && $0.keep < Qwen4ExpGDNDeferred.maxFusedReplayKeep
                ? ($0.keep + S) * (tape.nbytes + tapeGB.nbytes) / S : 0
        } ?? 0
        let unbuiltBytes = pending != nil && state?.ssmUnbuilt == true ? pending!.base.nbytes : 0
        let strictBytes = strictRoots.reduce(prefixBytes + unbuiltBytes) { $0 + $1.nbytes }
        let fullRetainedRoots = deferSSM ? strictRoots : [convStack]
        let fullRetainedBytes = deferSSM ? strictBytes : convStack.nbytes
        do {
            try recurrentState[0].stagePrefixReplay(
                modelLayerIndex: modelLayerIndex, positions: S,
                finalConv: convStack[(S - 1) ..< S], finalSSM: fused.stateFinal,
                materializedByteCount: materialized, evaluationRoots: kept,
                strictReplayRetainedByteCount: strictBytes,
                strictReplayRetainedRoots: strictRoots,
                fullAcceptanceRetainedByteCount: fullRetainedBytes,
                fullAcceptanceRetainedRoots: fullRetainedRoots,
                deferFinalSSM: deferSSM,
                replay: { keep in
                    if keep >= S { return CBv2RecurrentLayerState(conv: convStack[(S - 1) ..< S], ssm: fused.stateFinal) }
                    var nextReplay: CBv2RecurrentLayerState.PendingReplay?
                    let nextSSM: () -> MLXArray
                    if let pairBase {
                        let totalKeep = 4 + keep
                        nextSSM = {
                            Qwen4ExpGDNDeferred.fold(
                                base: pairBase.base, tape: pairBase.tape8, tapeGB: pairBase.tapeGB8,
                                keep: totalKeep, valueHeads: valueHeads)
                        }
                        if useFusedReplay, totalKeep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep {
                            nextReplay = .init(
                                base: pairBase.base, tape: pairBase.tape8,
                                tapeGB: pairBase.tapeGB8, keep: totalKeep)
                        }
                    } else if useFusedReplay, let pending,
                        pending.keep + keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep
                    {
                        let combinedTape = carried ? tape : contiguous(
                            concatenated([pending.tape[0..., 0 ..< pending.keep], tape], axis: 1))
                        let combinedGB = carried ? tapeGB : contiguous(
                            concatenated([pending.tapeGB[0..., 0 ..< pending.keep], tapeGB], axis: 1))
                        let totalKeep = pending.keep + keep
                        nextSSM = {
                            Qwen4ExpGDNDeferred.fold(
                                base: pending.base, tape: combinedTape, tapeGB: combinedGB,
                                keep: totalKeep, valueHeads: valueHeads)
                        }
                        nextReplay = .init(
                            base: pending.base, tape: combinedTape, tapeGB: combinedGB, keep: totalKeep)
                    } else {
                        let base = ssmOf()
                        nextSSM = {
                            keep <= 0 ? base : Qwen4ExpGDNDeferred.fold(
                                base: base, tape: tape, tapeGB: tapeGB, keep: keep,
                                valueHeads: valueHeads)
                        }
                        if useFusedReplay, keep > 0, keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep {
                            nextReplay = .init(
                                base: base, tape: tape, tapeGB: tapeGB, keep: keep)
                        }
                    }
                    let conv = keep == 0 ? convState : convStack[(keep - 1) ..< keep]
                    // The next step replays `nextReplay` in registers: build the fold only if read.
                    if Qwen4ExpGDNDeferred.lazyFold, let nextReplay {
                        return CBv2RecurrentLayerState(
                            conv: conv, deferredSSM: nextSSM, pendingReplay: nextReplay)
                    }
                    return CBv2RecurrentLayerState(conv: conv, ssm: nextSSM(), pendingReplay: nextReplay)
                })
        } catch {
            preconditionFailure(
                "Qwen4 deferred GDN replay stage failed at layer \(modelLayerIndex): \(error)")
        }
        // The caller projects this window together with the next one.
        if beforeOutput { return fused.normed.reshaped(B, S, -1) }
        // `out_proj`'s first weights, read beside the window step.
        let projectionOutInput = Qwen4ExpWeightWarm.before(
            fused.normed.reshaped(B, S, -1), .recurrentOut, weights: [outProj.weight],
            anchor: qkv)
        if qwen4NarrowTile,
            let narrow = Qwen4ExpNarrowProjection.apply(
                outProj, projectionOutInput, role: .outProjection)
        {
            return narrow
        }
        if let wideNormedSums,
            let fast = Qwen4ExpWideWindow.applyWideQ8(
                outProj, projectionOutInput, plain: true, precomputedSums: wideNormedSums)
        {
            return fast
        }
        return Qwen4ExpAffineQMM.apply(outProj, projectionOutInput, tile: qwen4Tile ? true : nil)
    }
}

// MARK: - Small-window (S=2,3,4) dv-split (256-512 TGs, 48-58 GPR, 0 B spill, 1.1-2.2 KiB TGP)

extension Qwen4ExpGDNDeferred {
    private struct SmallDVCfg: Hashable {
        let label: String
        let nsg: Int
        let rps: Int
        var sliceRows: Int { nsg * rps }
        var nslices: Int { 128 / sliceRows }
    }

    private struct SmallDVLaunchKey: Hashable {
        let steps: Int
        let cfg: SmallDVCfg
        let replay: Bool
        let carry: Bool
        let prevKeep: Int
    }

    private struct SmallDVPair {
        let cfg: SmallDVCfg
        let step: MLXFast.MLXFastKernel.Launch
        let norm: MLXFast.MLXFastKernel.Launch
        let carry: Bool
    }

    private static let smallDVCfgs: [SmallDVCfg] = [
        .init(label: "8s", nsg: 8, rps: 2),
        .init(label: "16s", nsg: 4, rps: 2),
    ]

    private static let smallDVMode: String = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_SMALL_DVSPLIT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["force", "8s", "16s"].contains(r ?? "") { return r! }
        return ["0", "false", "off", "no"].contains(r ?? "") ? "off" : "race"
    }()

    private static let smallDVLock = NSLock()
    nonisolated(unsafe) private static var smallDVLaunchCache: [SmallDVLaunchKey: SmallDVPair] = [:]
    nonisolated(unsafe) private static var smallDVSelected: [Int: SmallDVCfg] = [:]
    nonisolated(unsafe) private static var smallDVReplaySelected: [Int: SmallDVCfg] = [:]

    private static func smallDVStepSource(nsg: Int, rps: Int, replay: Bool) -> String {
        let sliceRows = nsg * rps
        let replayBlock = replay ? """
            const int pk = prev_keep;
            #pragma clang loop unroll(disable)
            for (int ps = 0; ps < pk; ++ps) {
              const float g_v = prev_gb[(size_t(ps) * HV + hv) * 2];
              const float beta_v = prev_gb[(size_t(ps) * HV + hv) * 2 + 1];
              const device T* k_ = prev_tape + ((size_t(ps) * 3 + 1) * HV + hv) * D;
              const device T* v_ = prev_tape + ((size_t(ps) * 3 + 2) * HV + hv) * D;
              if (CARRY && y_slice == 0u && sg < 3u) {
                *(device V*)(tape + ((uint(ps) * 3u + sg) * HV + hv) * D + 4u * lane) =
                    *(const device V*)(prev_tape + ((uint(ps) * 3u + sg) * HV + hv) * D + 4u * lane);
              }
              if (CARRY && y_slice == 0u && sg == 0u && lane == 0u) {
                tape_gb[(size_t(ps) * HV + hv) * 2] = g_v;
                tape_gb[(size_t(ps) * HV + hv) * 2 + 1] = beta_v;
              }
              const device T* keys = k_ + 4u * dk_idx;
              T k_reg[4];
              if ((reinterpret_cast<ulong>(keys) & 7ul) == 0) {
                const metal::vec<T, 4> kv = *(const device metal::vec<T, 4>*)keys;
                for (int i = 0; i < 4; ++i) k_reg[i] = kv[i];
              } else {
                for (int i = 0; i < 4; ++i) k_reg[i] = keys[i];
              }
              float kv_mem[RPS];
              for (int r = 0; r < RPS; ++r) {
                kv_mem[r] = 0.0f;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  float kv_comp = 0.0f;
                  for (int i = 0; i < n_per_t; ++i) {
                    state[r][i] = state[r][i] * g_v;
                    auto prod = state[r][i] * k_reg[i];
                    auto corr = prod - kv_comp;
                    auto next_s = kv_mem[r] + corr;
                    kv_comp = (next_s - kv_mem[r]) - corr;
                    kv_mem[r] = next_s;
                  }
                }
              }
              for (int r = 0; r < RPS; ++r) kv_mem[r] = simd_sum(kv_mem[r]);
              for (int r = 0; r < RPS; ++r) {
                const uint dv_idx = dv_base + sg * uint(RPS) + uint(r);
                auto delta = (v_[dv_idx] - kv_mem[r]) * beta_v;
                for (int i = 0; i < n_per_t; ++i) state[r][i] = state[r][i] + k_reg[i] * delta;
              }
            }
            """ : ""
        let tapeOff = replay ? "(CARRY ? uint(pk) : 0u) + uint(s)" : "uint(s)"
        let stateLoad = Qwen4ExpGDNFusedStep.vecStateLoad.replacingOccurrences(of: "state_rows", with: "state")
        return """
        static_assert(HK == 16 && HV == 32 && C == 8192 && RPS == \(rps) && (S >= 2 && S <= 4), "small dv");
        constexpr int D = 128, n_per_t = 4;
        constexpr uint NSG = \(nsg), SLICE_ROWS = \(sliceRows)u;
        using V = metal::vec<T, 4>;
        using VR = metal::vec<T, RPS>;
        const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
        const uint y_slice = threadgroup_position_in_grid.y, hv = threadgroup_position_in_grid.z;
        const uint hk = hv / uint(HV / HK), bb = 0, dk_idx = lane, dv_base = y_slice * SLICE_ROWS;
        threadgroup V tq[S * 32];
        threadgroup V tk[S * 32];
        threadgroup T tv[S * \(sliceRows)];
        threadgroup float tg_g[S];
        threadgroup float tg_beta[S];
        float state[RPS][n_per_t];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RPS; ++r) {
          const uint dv_row = dv_base + sg * uint(RPS) + uint(r);
          \(stateLoad)
        }
        \(replayBlock)
        for (uint job = sg; job < 3u * uint(S); job += NSG) {
          const int s = int(job / 3u);
          const uint which = job % 3u;
          if (which == 2u && y_slice > 0u && lane >= (SLICE_ROWS / 4u)) continue;
          const uint ch_off = (which == 2u && y_slice > 0u) ? (dv_base + 4u * lane) : (4u * lane);
          const uint channel = (which == 0u ? hk : (which == 1u ? HK + hk : 2u * HK + hv)) * D + ch_off;
          const bool write_conv = (y_slice == 0u) && (which == 2u || (hv % uint(HV / HK)) == 0u);
          V rows[4];
          for (int tap = 0; tap < 4; ++tap) {
            const int j = s + tap;
            rows[tap] = j < 3
                ? qwen4_gdn_read4(st + j * st_strides[1] + channel * st_strides[2], st_strides[2])
                : qwen4_gdn_read4(qkv + (j - 3) * qkv_strides[1] + channel * qkv_strides[2], qkv_strides[2]);
            if (write_conv && tap != 0) {
              *(device V*)(conv_stack + (s * 3 + tap - 1) * C + channel) = rows[tap];
            }
          }
          V x;
          for (int i = 0; i < 4; ++i) {
            const V w = qwen4_gdn_read4(cw + (channel + uint(i)) * cw_strides[0], cw_strides[1]);
            float acc = 0.0;
            for (int tap = 0; tap < 4; ++tap) acc += static_cast<float>(rows[tap][i]) * w[tap];
            const T conv = static_cast<T>(acc);
            const T sig = Qwen4StepConvSigmoid()(conv);
            x[i] = conv * sig;
          }
          if (which != 2u) {
            T total = static_cast<T>(0);
            for (int i = 0; i < 4; ++i) {
              const T squared = x[i] * x[i];
              total = squared + total;
            }
            total = static_cast<T>(simd_sum(static_cast<float>(total)));
            total = static_cast<T>(0) + total;
            const T shifted = total + static_cast<T>(1e-6f);
            const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
            const T scale = qs[0];
            for (int i = 0; i < 4; ++i) {
              T yv = x[i] * inv;
              if (which == 0u) yv = yv * scale;
              x[i] = yv;
            }
          }
          if (which == 0u) tq[s * 32 + int(lane)] = x;
          else if (which == 1u) tk[s * 32 + int(lane)] = x;
          else if (lane < (SLICE_ROWS / 4u)) {
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) tv[s * int(SLICE_ROWS) + int(4u * lane) + i] = x[i];
          }
          if (y_slice == 0u) *(device V*)(tape + ((\(tapeOff)) * 3u + which) * HV * D + hv * D + 4u * lane) = x;
        }
        if (sg == NSG - 1u && lane < uint(S)) {
          const uint s = lane;
          const T av = ga[s * ga_strides[1] + hv * ga_strides[2]];
          const T bv = gb[s * gb_strides[1] + hv * gb_strides[2]];
          const T sp = Qwen4StepLogAddExp()(av + dtb[hv * dtb_strides[0]], static_cast<T>(0));
          const float decay = -metal::precise::exp(static_cast<float>(alog[hv * alog_strides[0]]));
          const float g = metal::precise::exp(decay * static_cast<float>(sp));
          const float beta = static_cast<float>(Qwen4StepSigmoid()(bv));
          tg_g[s] = g; tg_beta[s] = beta;
          if (y_slice == 0u) {
            tape_gb[((\(tapeOff)) * HV + hv) * 2] = g;
            tape_gb[((\(tapeOff)) * HV + hv) * 2 + 1] = beta;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = 0; s < S; ++s) {
          const float g_v = tg_g[s], beta_v = tg_beta[s];
          const V k_vec = tk[s * 32 + int(lane)], q_vec = tq[s * 32 + int(lane)];
          VR result;
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < RPS; ++r) {
            const float v_s = static_cast<float>(tv[s * int(SLICE_ROWS) + int(sg * uint(RPS)) + r]);
            float kv_mem = 0.0f;
            {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              float kv_comp = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < n_per_t; ++i) {
                state[r][i] = state[r][i] * g_v;
                auto prod = state[r][i] * k_vec[i];
                auto corr = prod - kv_comp;
                auto next_s = kv_mem + corr;
                kv_comp = (next_s - kv_mem) - corr;
                kv_mem = next_s;
              }
            }
            kv_mem = simd_sum(kv_mem);
            const auto delta = (v_s - kv_mem) * beta_v;
            float out = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < n_per_t; ++i) { state[r][i] = state[r][i] + k_vec[i] * delta; out += state[r][i] * q_vec[i]; }
            result[r] = static_cast<T>(simd_sum(out));
          }
          if (lane == 0u) *(device VR*)(y_raw + (uint(s) * HV + hv) * D + dv_base + sg * uint(RPS)) = result;
        }
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < RPS; ++r) {
          const uint dv_row = dv_base + sg * uint(RPS) + uint(r);
          device float* o_state = state_final + (hv * D + dv_row) * D;
          \(Qwen4ExpGDNFusedStep.vecStateStore)
        }
        """
    }

    private static let smallDVNormSource = """
        constexpr int D = 128;
        using V = metal::vec<T, 4>;
        const uint lane = thread_index_in_simdgroup;
        const uint norm_s = threadgroup_position_in_grid.y;
        const uint hv = threadgroup_position_in_grid.z;
        const V vals = *(const device V*)(y_raw + (norm_s * HV + hv) * D + 4u * lane);
        const V z = qwen4_gdn_read4(zg + norm_s * zg_strides[1] + hv * zg_strides[2] + 4u * lane * zg_strides[3], zg_strides[3]);
        const V w_pre = qwen4_gdn_read4(nw + 4u * lane * nw_strides[0], nw_strides[0]);
        float thread_x[4], acc = 0.0f;
        for (int i = 0; i < 4; ++i) { thread_x[i] = vals[i]; acc += thread_x[i] * thread_x[i]; }
        acc = simd_sum(acc);
        acc = simd_sum(lane == 0u ? acc : 0.0f);
        const float inv_mean = metal::precise::rsqrt(acc / D + eps[0]);
        V result;
        for (int i = 0; i < 4; ++i) {
          const T normed = w_pre[i] * static_cast<T>(thread_x[i] * inv_mean);
          result[i] = static_cast<T>(Qwen4StepSigmoid()(static_cast<float>(z[i])) * static_cast<float>(normed));
        }
        *(device V*)(y + (norm_s * HV + hv) * D + 4u * lane) = result;
        """

    private static let smallDVNormKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_small_dvsplit_norm",
        inputNames: ["y_raw", "zg", "nw", "eps"],
        outputNames: ["y"],
        source: smallDVNormSource,
        header: Qwen4ExpGDNPackedWindow.header,
        ensureRowContiguous: false)

    private static let smallDVStepKernels: [SmallDVCfg: (plain: MLXFast.MLXFastKernel, replay: MLXFast.MLXFastKernel)] = {
        var out = [SmallDVCfg: (plain: MLXFast.MLXFastKernel, replay: MLXFast.MLXFastKernel)]()
        for cfg in smallDVCfgs {
            let plain = MLXFast.metalKernel(
                name: "qwen4_gdn_small_dvsplit_\(cfg.label)",
                inputNames: ["qkv", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs"],
                outputNames: ["y_raw", "conv_stack", "state_final", "tape", "tape_gb"],
                source: smallDVStepSource(nsg: cfg.nsg, rps: cfg.rps, replay: false),
                header: Qwen4ExpGDNPackedWindow.header,
                ensureRowContiguous: false)
            let replay = MLXFast.metalKernel(
                name: "qwen4_gdn_small_dvsplit_replay_\(cfg.label)",
                inputNames: ["qkv", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                             "prev_tape", "prev_gb", "prev_keep"],
                outputNames: ["y_raw", "conv_stack", "state_final", "tape", "tape_gb"],
                source: smallDVStepSource(nsg: cfg.nsg, rps: cfg.rps, replay: true),
                header: Qwen4ExpGDNPackedWindow.header,
                ensureRowContiguous: false)
            out[cfg] = (plain, replay)
        }
        return out
    }()

    private static func smallDVPair(
        steps: Int, cfg: SmallDVCfg, hk: Int, hv: Int, ch: Int, rps: Int, prevKeep: Int
    ) -> SmallDVPair? {
        let replay = prevKeep > 0
        guard rps == 4, (2 ... 4).contains(steps),
            !replay || (1 ... maxFusedReplayKeep).contains(prevKeep),
            Qwen4ExpGDNPackedWindow.covers(hk: hk, hv: hv, rps: rps),
            let pair = smallDVStepKernels[cfg]
        else { return nil }
        let carry = replay && Qwen4ExpGDNPackedWindow.canCarry(steps: steps, previous: prevKeep)
        let tapeSteps = steps + (carry ? prevKeep : 0)
        let key = SmallDVLaunchKey(steps: steps, cfg: cfg, replay: replay, carry: carry, prevKeep: prevKeep)
        return smallDVLock.withLock {
            if let hit = smallDVLaunchCache[key] { return hit }
            let k = replay ? pair.replay : pair.plain
            var args: [(String, any KernelTemplateArg)] = [
                ("T", MLX.DType.bfloat16), ("HK", hk), ("HV", hv),
                ("C", ch), ("S", steps), ("RPS", cfg.rps),
            ]
            if replay { args.append(("CARRY", carry)) }
            let st = k.prepare(
                template: args,
                grid: (32 * cfg.nsg, cfg.nslices, hv),
                threadGroup: (32 * cfg.nsg, 1, 1),
                outputShapes: [
                    [1, steps, hv, 128], [1, steps, 3, ch],
                    [1, hv, 128, 128], [1, tapeSteps, 3, hv, 128],
                    [1, tapeSteps, hv, 2],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32])
            let nm = smallDVNormKernel.prepare(
                template: [("T", MLX.DType.bfloat16), ("HV", hv)],
                grid: (32, steps, hv), threadGroup: (32, 1, 1),
                outputShapes: [[1, steps, hv, 128]], outputDTypes: [.bfloat16])
            let built = SmallDVPair(cfg: cfg, step: st, norm: nm, carry: carry)
            smallDVLaunchCache[key] = built
            return built
        }
    }

    private static func runSmallDVPair(
        _ pair: SmallDVPair,
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, ssm: MLXArray,
        prevTape: MLXArray?, prevTapeGB: MLXArray?, prevKeep: Int,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float
    ) -> Step? {
        var inputs = [qkv, a, b, convState, convWeight, ssm, aLog, dtBias, qScale.reshaped([1])]
        if prevKeep > 0 {
            guard let prevTape, let prevTapeGB else { return nil }
            inputs.append(contentsOf: [contiguous(prevTape), contiguous(prevTapeGB), keepScalars[prevKeep - 1]])
        }
        let st = pair.step(inputs)
        guard st.count == 5 else { return nil }
        let nm = pair.norm([st[0], z, normWeight, ResidualRMSNorm.Constants.shared.epsilon(eps)])
        guard nm.count == 1 else { return nil }
        return Step(normed: nm[0], convStack: st[1], stateFinal: st[2], tape: st[3], tapeGB: st[4])
    }

    static func smallDVSplitStep(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, ssm: MLXArray,
        prevTape: MLXArray?, prevTapeGB: MLXArray?, prevKeep: Int,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int, vec: Bool
    ) -> Step? {
        guard vec, qkv.ndim == 3, qkv.dim(0) == 1 else { return nil }
        let steps = qkv.dim(1)
        let cfg = smallDVLock.withLock { prevKeep > 0 ? smallDVReplaySelected[steps] : smallDVSelected[steps] }
        guard let cfg,
            convState.ndim == 3, convState.dtype == .bfloat16, convState.dim(0) == 1,
            convState.dim(1) == 3, convState.dim(2) == qkv.dim(2),
            ssm.shape == [1, valueHeads, 128, 128], ssm.dtype == .float32,
            prevKeep == 0 || (prevKeep >= 1 && prevKeep <= maxFusedReplayKeep
                && prevTape?.ndim == 5 && prevTape?.dim(0) == 1 && (prevTape?.dim(1) ?? 0) >= prevKeep
                && prevTape?.dim(2) == 3 && prevTape?.dim(3) == valueHeads && prevTape?.dim(4) == 128
                && prevTape?.dtype == .bfloat16
                && prevTapeGB?.ndim == 4 && prevTapeGB?.dim(0) == 1 && (prevTapeGB?.dim(1) ?? 0) >= prevKeep
                && prevTapeGB?.dim(2) == valueHeads && prevTapeGB?.dim(3) == 2
                && prevTapeGB?.dtype == .float32),
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: convWeight, aLog: aLog,
                dtBias: dtBias, qScale: qScale, normWeight: normWeight,
                keyHeads: keyHeads, valueHeads: valueHeads),
            let pair = smallDVPair(
                steps: steps, cfg: cfg, hk: keyHeads, hv: valueHeads,
                ch: qkv.dim(2), rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup, prevKeep: prevKeep)
        else { return nil }
        return runSmallDVPair(
            pair, qkv: qkv, z: z, a: a, b: b,
            convState: convState, convWeight: convWeight, ssm: ssm,
            prevTape: prevTape, prevTapeGB: prevTapeGB, prevKeep: prevKeep,
            aLog: aLog, dtBias: dtBias, qScale: qScale,
            normWeight: normWeight, eps: eps)
    }

    private static func prepareSmallDVSplit(
        _ gdn: Qwen35GatedDeltaNet, packed: [Int: Set<Int>], replayOK: Bool
    ) {
        smallDVLock.withLock {
            smallDVSelected.removeAll()
            smallDVReplaySelected.removeAll()
        }
        let mode = smallDVMode
        guard mode != "off",
            Qwen4ExpGDNPackedWindow.covers(
                hk: gdn.numKHeads, hv: gdn.numVHeads, rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup)
        else { return }
        let hk = gdn.numKHeads, hv = gdn.numVHeads, ch = gdn.convDim
        let rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        let qScale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        let cfgs = ["8s", "16s"].contains(mode) ? smallDVCfgs.filter { $0.label == mode } : smallDVCfgs
        var prevStep: Step? = nil
        var prevBase: MLXArray? = nil
        if replayOK {
            let qp = (MLXRandom.normal([1, 6, ch], key: MLXRandom.key(0x5344_0001))).asType(.bfloat16)
            let zp = (MLXRandom.normal([1, 6, hv, 128], key: MLXRandom.key(0x5344_0002))).asType(.bfloat16)
            let ap = (MLXRandom.normal([1, 6, hv], key: MLXRandom.key(0x5344_0003))).asType(.bfloat16)
            let bp = (MLXRandom.normal([1, 6, hv], key: MLXRandom.key(0x5344_0004))).asType(.bfloat16)
            let cp = (MLXRandom.normal([1, 3, ch], key: MLXRandom.key(0x5344_0005))).asType(.bfloat16)
            let sp = (MLXRandom.normal([1, hv, 128, 128], key: MLXRandom.key(0x5344_0006)) * 0.1).asType(.float32)
            eval(qp, zp, ap, bp, cp, sp)
            if let ps = step(
                qkv: qp, z: zp, a: ap, b: bp, convState: cp, convWeight: gdn.conv1d.weight,
                ssm: sp, aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: true)
            {
                eval(ps.convStack, ps.tape, ps.tapeGB)
                prevStep = ps
                prevBase = sp
            }
        }

        var summary = [String]()
        for s in 2 ... 4 {
            let end = ch + hv * 128
            var samples = [(MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray)]()
            let sampleOK = (try? withError { error -> Bool in
                for (i, sc) in [(Float(1), Float(0.1)), (Float(4), Float(1)), (Float(0.05), Float(0))].enumerated() {
                    let p = (MLXRandom.normal([1, s, end + 2 * hv], key: MLXRandom.key(UInt64(0x5344_1000 + s * 64 + i * 8))) * sc.0).asType(.bfloat16)
                    let cv = (MLXRandom.normal([1, 3, ch], key: MLXRandom.key(UInt64(0x5344_1001 + s * 64 + i * 8))) * sc.0).asType(.bfloat16)
                    let st = (MLXRandom.normal([1, hv, 128, 128], key: MLXRandom.key(UInt64(0x5344_1002 + s * 64 + i * 8))) * sc.1).asType(.float32)
                    try checkedEval([p, cv, st]); try error.check()
                    samples.append((
                        p[0..., 0..., 0 ..< ch],
                        p[0..., 0..., ch ..< end].reshaped(1, s, hv, 128),
                        p[0..., 0..., end ..< (end + hv)],
                        p[0..., 0..., (end + hv) ..< (end + 2 * hv)],
                        cv, st))
                }
                return true
            }) ?? false
            guard sampleOK, let rc = samples.first else { continue }

            func runInc(_ keep: Int, _ inp: (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray, MLXArray), _ curSSM: MLXArray) -> Step? {
                let incPacked = packed[s]?.contains(keep) == true
                if keep > 0, let ps = prevStep {
                    return stepWithPrevReplay(
                        qkv: inp.0, z: inp.1, a: inp.2, b: inp.3,
                        convState: ps.convStack[0..., (keep - 1) ..< keep].reshaped(1, 3, ch),
                        convWeight: gdn.conv1d.weight, baseSSM: curSSM,
                        prevTape: ps.tape, prevTapeGB: ps.tapeGB, prevKeep: keep,
                        aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                        normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                        keyHeads: hk, valueHeads: hv, vec: true, packed: incPacked)
                }
                return step(
                    qkv: inp.0, z: inp.1, a: inp.2, b: inp.3,
                    convState: inp.4, convWeight: gdn.conv1d.weight, ssm: curSSM,
                    aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                    normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                    keyHeads: hk, valueHeads: hv, vec: true, packed: incPacked)
            }

            func racePair(keep: Int, _ cand: SmallDVPair, against inc: SmallDVPair?) -> Double? {
                let cv = (keep > 0 ? prevStep?.convStack[0..., (keep - 1) ..< keep].reshaped(1, 3, ch) : nil) ?? rc.4
                let base0 = (keep > 0 ? prevBase : nil) ?? rc.5
                func timed(_ p: SmallDVPair?) -> Double? {
                    func chain(_ iters: Int) -> MLXArray? {
                        var cur = base0
                        for _ in 0 ..< iters {
                            let o: Step?
                            if let p {
                                o = runSmallDVPair(
                                    p, qkv: rc.0, z: rc.1, a: rc.2, b: rc.3,
                                    convState: cv, convWeight: gdn.conv1d.weight, ssm: cur,
                                    prevTape: keep > 0 ? prevStep?.tape : nil,
                                    prevTapeGB: keep > 0 ? prevStep?.tapeGB : nil, prevKeep: keep,
                                    aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                                    normWeight: gdn.norm.weight, eps: gdn.norm.eps)
                            } else {
                                o = runInc(keep, rc, cur)
                            }
                            guard let o else { return nil }
                            cur = o.stateFinal
                        }
                        return cur
                    }
                    guard let w = chain(4), (try? checkedEval(w)) != nil, let x = chain(24) else { return nil }
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    guard (try? checkedEval(x)) != nil else { return nil }
                    return Double(DispatchTime.now().uptimeNanoseconds - t0)
                }
                guard timed(cand) != nil, timed(inc) != nil else { return nil }
                var rs = [Double]()
                for t in 0 ..< 16 {
                    let sf = t % 2 == 1
                    guard let a = timed(sf ? cand : inc), let b = timed(sf ? inc : cand) else { return nil }
                    rs.append(sf ? a / max(b, 1) : b / max(a, 1))
                }
                return rs.sorted()[8]
            }

            // Plain (keep == 0)
            var bestCfg: SmallDVCfg? = nil
            var bestPair: SmallDVPair? = nil
            var notes = [String]()
            for cfg in cfgs {
                guard let pair = smallDVPair(steps: s, cfg: cfg, hk: hk, hv: hv, ch: ch, rps: rps, prevKeep: 0)
                else { continue }
                let exact = (try? withError { error -> Bool in
                    for inp in samples {
                        guard let want = runInc(0, inp, inp.5),
                            let got = runSmallDVPair(
                                pair, qkv: inp.0, z: inp.1, a: inp.2, b: inp.3,
                                convState: inp.4, convWeight: gdn.conv1d.weight, ssm: inp.5,
                                prevTape: nil, prevTapeGB: nil, prevKeep: 0,
                                aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                                normWeight: gdn.norm.weight, eps: gdn.norm.eps)
                        else { return false }
                        try error.check()
                        if !bitEqual(want.outputs, got.outputs) { return false }
                    }
                    return true
                }) ?? false
                guard exact else { notes.append("\(cfg.label)=MISMATCH"); continue }
                if mode == "force" || mode == cfg.label {
                    bestCfg = cfg; bestPair = pair; notes.append("\(cfg.label)=forced"); break
                }
                guard let r = racePair(keep: 0, pair, against: bestPair) else {
                    notes.append("\(cfg.label)=err"); continue
                }
                let cut = bestPair == nil ? 0.985 : 0.99
                if r < cut {
                    notes.append(String(format: "%@=%.4f*", cfg.label, r))
                    bestCfg = cfg; bestPair = pair
                } else {
                    notes.append(String(format: "%@=%.4f", cfg.label, r))
                }
            }
            if let bestCfg { smallDVLock.withLock { smallDVSelected[s] = bestCfg } }
            summary.append("S=\(s):\(notes.joined(separator: "/"))->\(bestCfg?.label ?? "inc")")

            // Replay (prevKeep in 1...6, verified on all 6 keeps, raced on keep=1)
            if let ps = prevStep, let pb = prevBase {
                var bestRCfg: SmallDVCfg? = nil
                var bestRPair: SmallDVPair? = nil
                var rnotes = [String]()
                for cfg in cfgs {
                    var errMsg = ""
                    let exact: Bool
                    do {
                        exact = try withError { error -> Bool in
                            for keep in 1 ... maxFusedReplayKeep {
                                guard let pair = smallDVPair(steps: s, cfg: cfg, hk: hk, hv: hv, ch: ch, rps: rps, prevKeep: keep)
                                else { errMsg = "pair-nil(k=\(keep))"; return false }
                                let cv = ps.convStack[0..., (keep - 1) ..< keep].reshaped(1, 3, ch)
                                guard let ref = stepWithPrevReplay(
                                    qkv: rc.0, z: rc.1, a: rc.2, b: rc.3,
                                    convState: cv, convWeight: gdn.conv1d.weight, baseSSM: pb,
                                    prevTape: ps.tape, prevTapeGB: ps.tapeGB, prevKeep: keep,
                                    aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                                    normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                                    keyHeads: hk, valueHeads: hv, vec: true, packed: false),
                                    let got = runSmallDVPair(
                                        pair, qkv: rc.0, z: rc.1, a: rc.2, b: rc.3,
                                        convState: cv, convWeight: gdn.conv1d.weight, ssm: pb,
                                        prevTape: ps.tape, prevTapeGB: ps.tapeGB, prevKeep: keep,
                                        aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                                        normWeight: gdn.norm.weight, eps: gdn.norm.eps)
                                else { errMsg = "run-nil(k=\(keep))"; return false }
                                let expected: [MLXArray] = pair.carry
                                    ? [ref.normed, ref.convStack, ref.stateFinal,
                                       concatenated([ps.tape[0..., 0 ..< keep], ref.tape], axis: 1),
                                       concatenated([ps.tapeGB[0..., 0 ..< keep], ref.tapeGB], axis: 1)]
                                    : ref.outputs
                                try error.check()
                                if !bitEqual(expected, got.outputs) {
                                    errMsg = "bits(k=\(keep),c=\(pair.carry))"
                                    return false
                                }
                            }
                            return true
                        }
                    } catch {
                        errMsg = "\(error)"; exact = false
                    }
                    guard exact else { rnotes.append("\(cfg.label)=MISMATCH(\(errMsg))"); continue }
                    guard let raceP = smallDVPair(steps: s, cfg: cfg, hk: hk, hv: hv, ch: ch, rps: rps, prevKeep: 1)
                    else { continue }
                    if mode == "force" || mode == cfg.label {
                        bestRCfg = cfg; bestRPair = raceP; rnotes.append("\(cfg.label)=forced"); break
                    }
                    guard let r = racePair(keep: 1, raceP, against: bestRPair) else {
                        rnotes.append("\(cfg.label)=err"); continue
                    }
                    let cut = bestRPair == nil ? 0.985 : 0.99
                    if r < cut {
                        rnotes.append(String(format: "%@=%.4f*", cfg.label, r))
                        bestRCfg = cfg; bestRPair = raceP
                    } else {
                        rnotes.append(String(format: "%@=%.4f", cfg.label, r))
                    }
                }
                if let bestRCfg { smallDVLock.withLock { smallDVReplaySelected[s] = bestRCfg } }
                summary.append("R\(s):\(rnotes.joined(separator: "/"))->\(bestRCfg?.label ?? "inc")")
            }
        }
        FileHandle.standardError.write(
            Data("[qwen4-gdn-small-dvsplit] \(summary.joined(separator: " | "))\n".utf8))
    }
}
