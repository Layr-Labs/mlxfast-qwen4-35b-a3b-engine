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

    /// The replay binds the previous tape as it is: a launch's whole output, rows
    /// `a ..< b` of one with a leading 1, or a concatenation, all dense. MLX's
    /// `contiguous` copies a dense array too when its buffer came back from the
    /// cache more than 16 KB too large. `DARKBLOOM_QWEN4_GDN_TAPE_IN_PLACE=0`
    /// keeps the call.
    static let tapeInPlace = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_TAPE_IN_PLACE")
    /// The joined replay tape (pending keep + this step) bound without a `contiguous` copy as well
    /// (iwantaname21, 32dd1d83). Kill: `DARKBLOOM_QWEN4_GDN_JOIN_IN_PLACE=0`.
    static let joinInPlace = tapeInPlace && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_JOIN_IN_PLACE")

    /// Maximum cumulative previous accepted steps replayed in registers inside
    /// `stepWithPrevReplay` before materializing a standalone `fold` flush.
    static let maxFusedReplayKeep = 6

    // MARK: keep-1 prefix carry (`Qwen4ExpGDNPackedWindow.keepOneEnabled`)

    /// `stepReplayKernelPrefix` with `PREV_KEEP` spelled 1: the same source pipeline
    /// (packed carry source, replay loop, lane sums), inputs, outputs and header.
    private static let stepReplayKernelPrefixKeepOne: MLXFast.MLXFastKernel? = {
        guard Qwen4ExpGDNPackedWindow.keepOneEnabled,
            let replay = deferredReplaySource(Qwen4ExpGDNPackedWindow.source(carry: true), packed: true),
            let one = Qwen4ExpGDNPackedWindow.keepOne(Qwen4ExpGDNPackedWindow.laneSummed(replay))
        else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_deferred_replay_packed_prefix"
                + (slidingConv ? "_sliding" : "") + "_keep1",
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps", "prev_tape", "prev_gb", "PREV_KEEP",
            ],
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb"],
            source: one,
            header: (slidingConv ? "#define QWEN4_SLIDING_CONV 1\n" : "")
                + Qwen4ExpGDNPackedWindow.header,
            ensureRowContiguous: false)
    }()

    /// `stepReplayKernelPrefixFixed` (`DARKBLOOM_QWEN4_GDN_FIXED_LAYOUT=1`) with `PREV_KEEP` spelled 1: the fixed
    /// carry text exactly as `makeStepKernel` builds it (lane sums, then the fixed strides), then the keep.
    private static let stepReplayKernelPrefixFixedKeepOne: MLXFast.MLXFastKernel? = {
        guard Qwen4ExpGDNPackedWindow.keepOneEnabled, Qwen4ExpGDNPackedWindow.fixedLayoutEnabled,
            let replay = deferredReplaySource(Qwen4ExpGDNPackedWindow.source(carry: true), packed: true),
            let one = Qwen4ExpGDNPackedWindow.keepOne(
                Qwen4ExpGDNPackedWindow.fixedLayout(Qwen4ExpGDNPackedWindow.laneSummed(replay)))
        else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_deferred_replay_packed_prefix_fixed"
                + (slidingConv ? "_sliding" : "") + "_keep1",
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps", "prev_tape", "prev_gb", "PREV_KEEP",
            ],
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb"],
            source: one,
            header: (slidingConv ? "#define QWEN4_SLIDING_CONV 1\n" : "")
                + Qwen4ExpGDNPackedWindow.header,
            ensureRowContiguous: false)
    }()

    private static let keepOneLock = NSLock()
    nonisolated(unsafe) private static var keepOnePassed = false
    nonisolated(unsafe) private static var keepOneFailed = false
    nonisolated(unsafe) private static var keepOneFixedPassed = false
    nonisolated(unsafe) private static var keepOneFixedFailed = false
    /// Load-time probes force the stock carry kernel (false) or its keep-1 twin (true).
    @TaskLocal static var keepOneProbe: Bool?

    /// The kernel a replay launch uses: the keep-1 twin only for the stock packed prefix
    /// kernel at keep 1, after its load-time comparison passed and none failed. The verdict
    /// is set at load, so the key and the prepared launch always agree while serving.
    private static func keepOneChoice(
        _ kernel: MLXFast.MLXFastKernel, carry: Bool, keep: Int
    ) -> MLXFast.MLXFastKernel {
        guard carry, keep == 1 else { return kernel }
        if kernel === stepReplayKernelPrefixFixed {
            // The fixed layout's carry has its own twin and its own comparison (fixed + keep 1
            // against the stock carry on views of one fused projection row).
            guard let twin = stepReplayKernelPrefixFixedKeepOne else { return kernel }
            let use = keepOneProbe ?? keepOneLock.withLock { keepOneFixedPassed && !keepOneFixedFailed }
            return use ? twin : kernel
        }
        guard let twin = stepReplayKernelPrefixKeepOne, kernel === stepReplayKernelPrefix else { return kernel }
        let use = keepOneProbe ?? keepOneLock.withLock { keepOnePassed && !keepOneFailed }
        return use ? twin : kernel
    }

    private static func noteKeepOneFixed(_ same: Bool) {
        let first = keepOneLock.withLock { () -> Bool in
            let first = same ? !keepOneFixedPassed : !keepOneFixedFailed
            if same { keepOneFixedPassed = true } else { keepOneFixedFailed = true }
            return first
        }
        guard first else { return }
        FileHandle.standardError.write(Data((same
            ? "[qwen4-gdn-keep1] fixed layout prefix carry keep 1: bit-exact, served\n"
            : "[qwen4-gdn-keep1] fixed layout prefix carry keep 1: MISMATCH, off\n").utf8))
    }

    private static func noteKeepOne(_ same: Bool) {
        let first = keepOneLock.withLock { () -> Bool in
            let first = same ? !keepOnePassed : !keepOneFailed
            if same { keepOnePassed = true } else { keepOneFailed = true }
            return first
        }
        guard first else { return }
        FileHandle.standardError.write(Data((same
            ? "[qwen4-gdn-keep1] packed prefix carry keep 1: bit-exact, served\n"
            : "[qwen4-gdn-keep1] packed prefix carry keep 1: MISMATCH, off\n").utf8))
    }

    /// One mode for every recurrent layer of a verify transaction.
    static func active(positions: Int) -> Bool {
        enabledByEnvironment && verified && positions >= 2 && supports(positions: positions)
    }

    // MARK: kernels

    /// A causal four-tap convolution needs only the last three inputs.
    /// A wide verify keeps the incoming state and the projection alive
    /// until acceptance. The producer stores the final three rows densely.
    struct ConvReplay {
        let previous: MLXArray
        let projected: MLXArray
        /// The channels behind `projected`'s where they have an array of their own (v; `Qwen4ExpAccelQ8.Plan.apart`).
        var rest: MLXArray? = nil
        var roots: [MLXArray] { [previous, projected] + (rest.map { [$0] } ?? []) }

        private func rows(_ range: Range<Int>) -> MLXArray {
            guard let rest else { return projected[0..., range] }
            return concatenated([projected[0..., range], rest[0..., range]], axis: 2)
        }

        func prefix(_ keep: Int) -> MLXArray {
            if keep >= 3 {
                return contiguous(rows((keep - 3) ..< keep))
            }
            return concatenated([
                previous[0..., keep ..< 3], rows(0 ..< keep),
            ], axis: 1)
        }

        // Only for checks. Exercise exactly the slices used on rejection.
        func stack(final: MLXArray) -> MLXArray {
            let count = projected.dim(1)
            let strict = (1 ..< count).map { prefix($0) }
            return concatenated(strict + [final], axis: 0).reshaped(1, count, 3, previous.dim(2))
        }
    }

    // The S three-row convolution windows overlap. A contiguous S+2 row
    // output represents every prefix without retaining its input projection.
    private static let slidingConv = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_SLIDING_CONV")
    struct Step {
        let normed: MLXArray
        /// Full stack, overlapping windows in [1,S+2,C], or a final state.
        let storedConv: MLXArray
        var sliding = false
        var convStack: MLXArray {
            if sliding {
                let c = storedConv.dim(2), n = storedConv.dim(1)
                return asStrided(storedConv, [1, n - 2, 3, c], strides: [n * c, c, c, 1])
            }
            return replayConv?.stack(final: storedConv) ?? storedConv
        }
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

        var replayConv: ConvReplay? = nil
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
        vec: Bool, replay: Bool = false, packed: Bool = false, carry: Bool = false,
        fixed: Bool = false, prefetch: Bool = false
    ) -> MLXFast.MLXFastKernel? {
        let source = packed
            ? Qwen4ExpGDNPackedWindow.source(carry: carry) : deferredSource(vec: vec)
        guard let source,
            var src = replay ? deferredReplaySource(source, packed: packed) : source
        else { return nil }
        if packed { src = Qwen4ExpGDNPackedWindow.laneSummed(src) }
        if packed && fixed { src = Qwen4ExpGDNPackedWindow.fixedLayout(src) }
        if prefetch { src = slcPrefetchPrologue + src }
        let suffix = (packed ? (carry ? "_packed_prefix" : "_packed") : (vec ? "_vec" : ""))
            + (packed && fixed ? "_fixed" : "")
            + (prefetch ? "_prefetch" : "")
        let prefix = slidingConv ? "#define QWEN4_SLIDING_CONV 1\n" : ""
        return MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_deferred" + (replay ? "_replay" : "") + suffix + (slidingConv ? "_sliding" : ""),
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps",
            ] + (replay ? ["prev_tape", "prev_gb"] : [])
                + (replay && packed ? ["PREV_KEEP"] : [])
                + (prefetch ? ["pf_w"] : []),
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb"]
                + (prefetch ? ["pf_sink"] : []),
            source: src,
            header: prefix + (packed ? Qwen4ExpGDNPackedWindow.header : Qwen4ExpGDNFusedStep.header),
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
    // The same packed steps on the fixed decode layout (`Qwen4ExpGDNPackedWindow.fixedLayout`).
    private static let stepKernelPackedFixed = makeStepKernel(vec: true, packed: true, fixed: true)
    private static let stepReplayKernelPackedFixed = makeStepKernel(
        vec: true, replay: true, packed: true, fixed: true)
    private static let stepReplayKernelPrefixFixed = makeStepKernel(
        vec: true, replay: true, packed: true, carry: true, fixed: true)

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
    private static let foldLaunchCacheLimit = 160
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
        packed: Bool = false, fusedLayout: Bool = false, fixedProbe: Bool = false,
        prefetchWeight: MLXArray? = nil, forcePrefetch: Bool? = nil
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
        let fixed = usePacked && fusedLayout && Qwen4ExpGDNPackedWindow.fixedLayoutEnabled
            && (fixedProbe || Qwen4ExpGDNPackedWindow.fixedLayoutActive)
            && Qwen4ExpGDNPackedWindow.fixedShapes(
                qkv: qkv, z: z, a: a, b: b, convState: convState, convWeight: convWeight,
                aLog: aLog, dtBias: dtBias, normWeight: normWeight)
        let fixedKernel = fixed ? (carry ? stepReplayKernelPrefixFixed : stepReplayKernelPackedFixed) : nil
        guard let kernel = fixedKernel ?? (usePacked
            ? (carry ? stepReplayKernelPrefix : stepReplayKernelPacked)
            : (vec ? stepReplayKernelVec : stepReplayKernel))
        else { return nil }
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        let chosenKernel = keepOneChoice(kernel, carry: carry, keep: prevKeep)
        let boundTape: MLXArray = tapeInPlace ? prevTape : contiguous(prevTape)
        let boundGB: MLXArray = tapeInPlace ? prevTapeGB : contiguous(prevTapeGB)
        let usePF = usePacked && carry && (forcePrefetch ?? replayPrefetchSelected)
        let o: [MLXArray]
        if usePF, let pfW = prefetchWeight, pfW.nbytes == 8_388_608,
            let pfKernel = replayPrefetchTwin(chosenKernel)
        {
            let pfLaunch = cachedStepLaunch(
                for: StepLaunchKey(
                    kernel: ObjectIdentifier(pfKernel),
                    keyHeads: keyHeads,
                    valueHeads: valueHeads,
                    channels: channels,
                    steps: steps,
                    rowsPerSimdgroup: rps, prevKeep: prevKeep)
            ) {
                pfKernel.prepare(
                    template: [
                        ("T", MLX.DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads),
                        ("C", channels), ("S", steps), ("RPS", rps), ("PF_N", 524_288), ("PF_T", 8),
                    ],
                    grid: (1024, 1, valueHeads + 8),
                    threadGroup: (1024, 1, 1),
                    outputShapes: [
                        [1, steps, valueHeads, 128], slidingConv ? [1, steps + 2, channels] : [1, steps, 3, channels],
                        [1, valueHeads, 128, 128], [1, tapeSteps, 3, valueHeads, 128],
                        [1, tapeSteps, valueHeads, 2], [1],
                    ],
                    outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .uint32])
            }
            let raw = pfLaunch([
                qkv, z, a, b, convState, convWeight, baseSSM, aLog, dtBias, qScale.reshaped([1]),
                normWeight, epsilon, boundTape, boundGB, keepScalars[prevKeep - 1], pfW,
            ])
            guard raw.count == 6 else { return nil }
            o = Array(raw[0 ..< 5])
        } else {
            let launch = cachedStepLaunch(
                for: StepLaunchKey(
                    kernel: ObjectIdentifier(chosenKernel),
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
                return chosenKernel.prepare(
                    template: args,
                    grid: usePacked ? (1024, 1, valueHeads) : (32, 128 / rps, valueHeads),
                    threadGroup: usePacked ? (1024, 1, 1) : (32, 128 / rps, 1),
                    outputShapes: [
                        [1, steps, valueHeads, 128], slidingConv ? [1, steps + 2, channels] : [1, steps, 3, channels],
                        [1, valueHeads, 128, 128], [1, tapeSteps, 3, valueHeads, 128],
                        [1, tapeSteps, valueHeads, 2],
                    ],
                    outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32])
            }
            var inputs = [
                qkv, z, a, b, convState, convWeight, baseSSM, aLog, dtBias, qScale.reshaped([1]),
                normWeight, epsilon, boundTape, boundGB,
            ]
            if usePacked { inputs.append(keepScalars[prevKeep - 1]) }
            let raw = launch(inputs)
            guard raw.count == 5 else { return nil }
            o = raw
        }
        return Step(
            normed: o[0], storedConv: o[1], sliding: slidingConv, stateFinal: o[2], tape: o[3], tapeGB: o[4])
    }

    /// B == 1 verify window with the deferred state; nil where not covered.
    static func step(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, ssm: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int, vec: Bool,
        packed: Bool = false, fusedLayout: Bool = false, fixedProbe: Bool = false,
        prefetchWeight: MLXArray? = nil, forcePrefetch: Bool? = nil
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
        let fixed = usePacked && fusedLayout && Qwen4ExpGDNPackedWindow.fixedLayoutEnabled
            && (fixedProbe || Qwen4ExpGDNPackedWindow.fixedLayoutActive)
            && Qwen4ExpGDNPackedWindow.fixedShapes(
                qkv: qkv, z: z, a: a, b: b, convState: convState, convWeight: convWeight,
                aLog: aLog, dtBias: dtBias, normWeight: normWeight)
        guard let kernel = (fixed ? stepKernelPackedFixed : nil)
            ?? (usePacked ? stepKernelPacked : (vec ? stepKernelVec : stepKernel))
        else { return nil }
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        let usePF = usePacked && (forcePrefetch ?? stepPrefetchSelected)
        let o: [MLXArray]
        if usePF, let pfW = prefetchWeight, pfW.nbytes == 8_388_608,
            let pfKernel = fixed ? stepKernelPackedFixedPrefetch : stepKernelPackedPrefetch
        {
            let pfLaunch = cachedStepLaunch(
                for: StepLaunchKey(
                    kernel: ObjectIdentifier(pfKernel),
                    keyHeads: keyHeads,
                    valueHeads: valueHeads,
                    channels: channels,
                    steps: steps,
                    rowsPerSimdgroup: rps, prevKeep: 8)
            ) {
                pfKernel.prepare(
                    template: [
                        ("T", MLX.DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads),
                        ("C", channels), ("S", steps), ("RPS", rps), ("PF_N", 524_288), ("PF_T", 8),
                    ],
                    grid: (1024, 1, valueHeads + 8),
                    threadGroup: (1024, 1, 1),
                    outputShapes: [
                        [1, steps, valueHeads, 128], slidingConv ? [1, steps + 2, channels] : [1, steps, 3, channels],
                        [1, valueHeads, 128, 128], [1, steps, 3, valueHeads, 128],
                        [1, steps, valueHeads, 2], [1],
                    ],
                    outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .uint32])
            }
            let raw = pfLaunch([
                qkv, z, a, b, convState, convWeight, ssm, aLog, dtBias, qScale.reshaped([1]),
                normWeight, epsilon, pfW,
            ])
            guard raw.count == 6 else { return nil }
            o = Array(raw[0 ..< 5])
        } else {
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
                        [1, steps, valueHeads, 128], slidingConv ? [1, steps + 2, channels] : [1, steps, 3, channels],
                        [1, valueHeads, 128, 128], [1, steps, 3, valueHeads, 128],
                        [1, steps, valueHeads, 2],
                    ],
                    outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32])
            }
            let raw = launch([
                qkv, z, a, b, convState, convWeight, ssm, aLog, dtBias, qScale.reshaped([1]),
                normWeight, epsilon,
            ])
            guard raw.count == 5 else { return nil }
            o = raw
        }
        return Step(
            normed: o[0], storedConv: o[1], sliding: slidingConv, stateFinal: o[2], tape: o[3], tapeGB: o[4])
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

    // MARK: split fold (all cores)

    /// Kill: `DARKBLOOM_QWEN4_GDN_FOLD_SPLIT=0`. The fold's value rows are
    /// independent (no threadgroup memory; one lane sum per row), so `SPLIT`
    /// threadgroups of 16 SIMD groups share a head's 128 rows and every row runs
    /// the vector fold's own operations in order. 32 heads fill only 32 cores in
    /// the stock grid. Served only after `prepareFoldSplit` matched the vector
    /// fold bit for bit.
    static let foldSplitEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FOLD_SPLIT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    nonisolated(unsafe) static var foldSplitVerified = false
    /// KEEP buckets whose split won its load race on this machine.
    nonisolated(unsafe) static var foldSplitBuckets = Set<Int>()

    /// KEEP buckets: 0 = 1...3 (4 threadgroups a head), 1 = 4...8 and 2 = 9...16
    /// (2 threadgroups a head); -1 keeps the stock grid. 32-core oracle:
    /// 0.79-0.81 / 0.94-0.97 / 0.99 of the vector fold.
    private static func foldBucket(keep: Int) -> Int { keep <= 3 ? 0 : (keep <= 8 ? 1 : (keep <= 16 ? 2 : -1)) }
    private static func foldSplitWays(keep: Int) -> Int { foldBucket(keep: keep) == 0 ? 4 : 2 }
    private static func foldSplit(keep: Int) -> Int {
        let bucket = foldBucket(keep: keep)
        return bucket >= 0 && foldSplitBuckets.contains(bucket) ? foldSplitWays(keep: keep) : 1
    }

    private static let foldSplitKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_replay_fold_split",
        inputNames: ["base", "tape", "gb"],
        outputNames: ["o"],
        source: """
            constexpr int D = 128;
            constexpr int n_per_t = D / 32;
            constexpr uint NSG = 16u;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint hv = threadgroup_position_in_grid.z / uint(SPLIT);
            const uint part = threadgroup_position_in_grid.z % uint(SPLIT);
            const uint dk_idx = lane;
            float state[RPS][n_per_t];
            for (int r = 0; r < RPS; ++r) {
              const uint dv_row = part * uint(128 / SPLIT) + sg + NSG * uint(r);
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
                const uint dv_idx = part * uint(128 / SPLIT) + sg + NSG * uint(r);
                auto delta = (v_[dv_idx] - kv_mem[r]) * beta_v;
                for (int i = 0; i < n_per_t; ++i) {
                  state[r][i] = state[r][i] + k_reg[i] * delta;
                }
              }
            }
            for (int r = 0; r < RPS; ++r) {
              const uint dv_row = part * uint(128 / SPLIT) + sg + NSG * uint(r);
              device float* dst = o + (size_t(hv) * D + dv_row) * D + 4 * dk_idx;
              if ((reinterpret_cast<ulong>(dst) & 15ul) == 0) {
                *(device float4*)dst = float4(state[r][0], state[r][1], state[r][2], state[r][3]);
              } else {
                for (int i = 0; i < 4; ++i) dst[i] = state[r][i];
              }
            }
            """,
        ensureRowContiguous: true)

    private static func splitFold(
        base: MLXArray, tape: MLXArray, tapeGB: MLXArray, keep: Int, valueHeads: Int, split: Int
    ) -> MLXArray {
        let launch = cachedFoldLaunch(
            for: FoldLaunchKey(
                kernel: ObjectIdentifier(foldSplitKernel), valueHeads: valueHeads,
                rowsPerSimdgroup: 8 / split, keep: keep)
        ) {
            foldSplitKernel.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HV", valueHeads), ("RPS", 8 / split),
                    ("KEEP", keep), ("SPLIT", split),
                ],
                grid: (32, 16, valueHeads * split),
                threadGroup: (32, 16, 1),
                outputShapes: [[1, valueHeads, 128, 128]],
                outputDTypes: [.float32])
        }
        return launch([base.reshaped(valueHeads, 128, 128), tape, tapeGB])[0]
    }

    // Recover a strict prefix in groups of four value rows. The four
    // lanes of each quad own one correction apiece. The key and the
    // incoming state retain their original four-channel accumulation
    // order. A fully accepted round needs neither a record nor a replay.
    private static let quadFoldKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_replay_quad",
        inputNames: ["base", "tape", "gb"], outputNames: ["o"],
        source: """
            constexpr int D = 128;
            using V = vec<T, 4>;
            const uint lane = thread_index_in_simdgroup;
            const uint hv = threadgroup_position_in_grid.z;
            const uint row = (threadgroup_position_in_grid.y * uint(G) + simdgroup_index_in_threadgroup) * 4u;
            const uint at = (hv * D + row) * D + 4u * lane;
            float4 st[4];
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < 4; ++r) {
              const device float* p = base + at + r * D;
              if ((reinterpret_cast<ulong>(p) & 15ul) == 0) st[r] = *(const device float4*)p;
              else st[r] = float4(p[0], p[1], p[2], p[3]);
            }
            const device T* key = tape + (HV + hv) * D + 4u * lane;
            const device T* val = tape + (2 * HV + hv) * D + row + (lane & 3u);

            _Pragma("clang loop unroll_count(8)")
            for (uint i = 0; i < uint(KEEP); ++i) {
              const uint b = (i * HV + hv) * 2u;
              const float2 gate = float2(gb[b], gb[b + 1u]);
              const uint off = i * (3 * HV * D);
              const float4 k = float4(key[off], key[off + 1u], key[off + 2u], key[off + 3u]);
              const T v = val[off];

              float parts[4];
              _Pragma("clang loop unroll(full)")
              for (uint r = 0; r < 4; ++r) {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                st[r] *= gate.x;
                const float a = st[r][0] * k.x;
                const float b1 = st[r][1] * k.y;
                const float ab = a + b1;
                const float e1 = (ab - a) - b1;
                const float c = st[r][2] * k.z - e1;
                const float abc = ab + c;
                const float e2 = (abc - ab) - c;
                parts[r] = abc + (st[r][3] * k.w - e2);
              }
              const float total = qwen4_lane_sum<4>(parts, lane);
              const float correction = (float(v) - total) * gate.y;
              _Pragma("clang loop unroll(full)")
              for (uint r = 0; r < 4; ++r)
                st[r] += k * quad_broadcast(correction, ushort(r));
            }
            _Pragma("clang loop unroll(full)")
            for (uint r = 0; r < 4; ++r)
              *(device float4*)(o + at + r * D) = st[r];
            """,
        header: "using namespace metal;\n" + Qwen4ExpLaneSums.header,
        ensureRowContiguous: true)

    private static func quadFold(
        base: MLXArray, tape: MLXArray, tapeGB: MLXArray, keep: Int
    ) -> MLXArray {
        let launch = cachedFoldLaunch(
            for: FoldLaunchKey(
                kernel: ObjectIdentifier(quadFoldKernel), valueHeads: 32,
                rowsPerSimdgroup: 4, keep: keep)
        ) {
            quadFoldKernel.prepare(
                template: [("T", MLX.DType.bfloat16), ("HV", 32), ("KEEP", keep), ("G", 2)],
                grid: (32, 32, 32), threadGroup: (32, 2, 1),
                outputShapes: [[1, 32, 128, 128]], outputDTypes: [.float32])
        }
        return launch([base.reshaped(32, 128, 128), tape, tapeGB])[0]
    }

    nonisolated(unsafe) private static var quadFoldBuckets: UInt8 = 0
    private static func quadFoldBit(_ keep: Int) -> UInt8 {
        switch keep {
        case 4 ... 8: return 1
        case 9 ... 16: return 2
        case 17 ... 128: return 4
        default: return 0
        }
    }

    /// Compare with the active implementation, including its split choice.
    /// Collect the new choices locally so a probe never races itself.
    static func prepareQuadFold(valueHeads: Int) {
        guard valueHeads == 32, foldVecEnabled, foldRPS == 8,
            Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_QUAD_FOLD")
        else { return }
        var winners: UInt8 = 0
        for keep in [4, 5, 6, 7, 8, 11, 16, 17, 24, 31, 64, 103] {
            let p = foldProbe(keep: keep, valueHeads: 32, seed: 7100 + keep)
            let reference = fold(
                base: p.base, tape: p.tape, tapeGB: p.gb, keep: keep, valueHeads: 32)
            let proposed = quadFold(base: p.base, tape: p.tape, tapeGB: p.gb, keep: keep)
            guard bitEqual([reference], [proposed]) else { return }
        }
        for keep in [6, 12, 24] {
            let probes = (0 ..< 3).map {
                foldProbe(keep: keep, valueHeads: 32, seed: 8000 + keep * 10 + $0)
            }
            let won = (try? withError { _ -> Bool in
                try checkedEval(probes.flatMap { [$0.base, $0.tape, $0.gb] })
                return try Qwen4ExpKernelChoice.preferAlternative(
                    "gdn quad fold \(keep)", outputs: 1, timeGraphConstruction: false,
                    trials: 16, cutoff: 0.98
                ) { alt, sample in
                    let p = probes[sample]
                    var state = p.base
                    for _ in 0 ..< 16 {
                        if alt {
                            state = quadFold(base: state, tape: p.tape, tapeGB: p.gb, keep: keep)
                        } else {
                            state = fold(
                                base: state, tape: p.tape, tapeGB: p.gb, keep: keep, valueHeads: 32)
                        }
                    }
                    return [state]
                }
            }) ?? false
            if won { winners |= quadFoldBit(keep) }
        }
        quadFoldBuckets = winners
    }

    /// A normal-scale probe: random state, tape and gates in their live ranges.
    private static func foldProbe(keep: Int, valueHeads hv: Int, seed: Int)
        -> (base: MLXArray, tape: MLXArray, gb: MLXArray)
    {
        let ks = MLXRandom.split(key: MLXRandom.key(UInt64(0x4653_0000 + seed)), into: 4)
        let base = MLXRandom.normal([hv, 128, 128], key: ks[0])
        let tape = (MLXRandom.normal([1, keep, 3, hv, 128], key: ks[1]) * 0.3).asType(.bfloat16)
        let g = MLXRandom.uniform(low: Float(0.85), high: Float(0.99), [1, keep, hv, 1], key: ks[2])
        let b = MLXRandom.uniform(low: Float(0.1), high: Float(0.9), [1, keep, hv, 1], key: ks[3])
        return (base, tape, concatenated([g, b], axis: 3))
    }

    /// Load time: the split fold against the vector fold, bit for bit, at KEEP
    /// 1/2/3/4/8/16; then each KEEP bucket races its split against the stock
    /// grid on a 30-layer chain of folds and keeps the split only if it wins.
    static func prepareFoldSplit(valueHeads hv: Int) {
        quadFoldBuckets = 0
        foldSplitVerified = false
        foldSplitBuckets = []
        guard foldSplitEnabled, foldVecEnabled, foldRPS == 8 else { return }
        var ok = true
        for keep in [1, 2, 3, 4, 8, 16] where ok {
            let p = foldProbe(keep: keep, valueHeads: hv, seed: keep)
            let stock = fold(base: p.base, tape: p.tape, tapeGB: p.gb, keep: keep, valueHeads: hv)
            let split = splitFold(
                base: p.base, tape: p.tape, tapeGB: p.gb, keep: keep, valueHeads: hv,
                split: foldSplitWays(keep: keep))
            ok = bitEqual([stock], [split])
        }
        guard ok else {
            FileHandle.standardError.write(Data("[qwen4-gdn-fold-split] MISMATCH, stock fold serves\n".utf8))
            return
        }
        var picks = [String]()
        for (bucket, keep, name) in [(0, 2, "k1-3/s4"), (1, 4, "k4-8/s2"), (2, 16, "k9-16/s2")] {
            let probes = (0 ..< 3).map { foldProbe(keep: keep, valueHeads: hv, seed: 100 * keep + $0) }
            try? checkedEval(probes.flatMap { [$0.base, $0.tape, $0.gb] })
            let wins = (try? withError { _ in
                try Qwen4ExpKernelChoice.preferAlternative(
                    "gdn fold split \(name)", outputs: 1, timeGraphConstruction: false,
                    trials: 12, cutoff: 0.98
                ) { alt, i in
                    let p = probes[i]
                    var state = p.base
                    for _ in 0 ..< 30 {
                        state = alt
                            ? splitFold(
                                base: state, tape: p.tape, tapeGB: p.gb, keep: keep, valueHeads: hv,
                                split: foldSplitWays(keep: keep))
                            : fold(base: state, tape: p.tape, tapeGB: p.gb, keep: keep, valueHeads: hv)
                    }
                    return [state]
                }
            }) ?? false
            if wins { foldSplitBuckets.insert(bucket) }
            picks.append("\(name)=\(wins ? "split" : "stock")")
        }
        foldSplitVerified = !foldSplitBuckets.isEmpty
        FileHandle.standardError.write(Data(
            "[qwen4-gdn-fold-split] bit-exact at KEEP 1/2/3/4/8/16; \(picks.joined(separator: " ")) (ratios: qwen4-kernel-choice gdn fold split lines)\n".utf8))
    }

    /// The state after the first `keep` window positions, from the base state
    /// the window started from.
    static func fold(
        base: MLXArray, tape: MLXArray, tapeGB: MLXArray, keep: Int, valueHeads: Int
    ) -> MLXArray {
        if valueHeads == 32, quadFoldBuckets & quadFoldBit(keep) != 0 {
            return quadFold(base: base, tape: tape, tapeGB: tapeGB, keep: keep)
        }
        let rps = foldRPS
        if foldSplitVerified, foldVecEnabled, rps == 8, case let split = foldSplit(keep: keep), split > 1 {
            return splitFold(
                base: base, tape: tape, tapeGB: tapeGB, keep: keep, valueHeads: valueHeads, split: split)
        }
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

    /// Extra-threadgroup SLC weight prefetching for `pairStep` (`DARKBLOOM_QWEN4_GDN_PAIR_PREFETCH=0` disables).
    /// Launches `HV + 8` threadgroups (40 TGs = all 40 M5 Max cores) so 8 idle cores stream `gdn.outProj.weight` (8.4 MB) into SLC.
    private static let pairPrefetchFlag = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PAIR_PREFETCH")
    nonisolated(unsafe) private static var pairPrefetchSelected = false
    /// Extra-threadgroup SLC weight prefetching for single-window packed `step` (`W=2..4`, 32 -> 40 TGs).
    /// `DARKBLOOM_QWEN4_GDN_STEP_PREFETCH=0` disables.
    private static let stepPrefetchFlag = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_STEP_PREFETCH")
    nonisolated(unsafe) private static var stepPrefetchSelected = false

    private static let slcPrefetchPrologue = """
        if (threadgroup_position_in_grid.z >= uint(HV)) {
          const uint pf_tg = threadgroup_position_in_grid.z - uint(HV);
          const uint tid = thread_index_in_threadgroup;
          const uint stride = uint(PF_T) * 1024u;
          const device uint4* pf = (const device uint4*)pf_w;
          uint acc = 0u;
          for (uint i = pf_tg * 1024u + tid; i < uint(PF_N); i += stride) {
            const uint4 v = pf[i];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
          }
          if (acc == 0x9E3779B9u && tid == 0x7F4A7C15u) { pf_sink[0] = acc; }
          return;
        }
        """

    private static let pairKernelPrefetch: MLXFast.MLXFastKernel? = {
        guard let source = Qwen4ExpGDNPackedWindow.pairSource() else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_deferred_pair_prefetch",
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps", "pf_w",
            ],
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb", "y_sums", "pf_sink"],
            source: slcPrefetchPrologue + source, header: Qwen4ExpGDNPackedWindow.header,
            ensureRowContiguous: false)
    }()

    private static let stepKernelPackedPrefetch = makeStepKernel(vec: true, packed: true, prefetch: true)
    private static let stepKernelPackedFixedPrefetch = makeStepKernel(vec: true, packed: true, fixed: true, prefetch: true)
    /// Extra-threadgroup SLC weight prefetching for packed prefix `stepWithPrevReplay` (`keep=1..6`, 32 -> 40 TGs).
    /// `DARKBLOOM_QWEN4_GDN_REPLAY_PREFETCH=0` disables.
    private static let replayPrefetchFlag = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_REPLAY_PREFETCH")
    nonisolated(unsafe) private static var replayPrefetchSelected = false
    private static let stepReplayKernelPrefixPrefetch = makeStepKernel(
        vec: true, replay: true, packed: true, carry: true, prefetch: true)
    private static let stepReplayKernelPrefixFixedPrefetch = makeStepKernel(
        vec: true, replay: true, packed: true, carry: true, fixed: true, prefetch: true)
    private static let stepReplayKernelPrefixKeepOnePrefetch: MLXFast.MLXFastKernel? = {
        guard Qwen4ExpGDNPackedWindow.keepOneEnabled,
            let replay = deferredReplaySource(Qwen4ExpGDNPackedWindow.source(carry: true), packed: true),
            let one = Qwen4ExpGDNPackedWindow.keepOne(Qwen4ExpGDNPackedWindow.laneSummed(replay))
        else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_deferred_replay_packed_prefix"
                + (slidingConv ? "_sliding" : "") + "_keep1_prefetch",
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps", "prev_tape", "prev_gb", "PREV_KEEP", "pf_w",
            ],
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb", "pf_sink"],
            source: slcPrefetchPrologue + one,
            header: (slidingConv ? "#define QWEN4_SLIDING_CONV 1\n" : "")
                + Qwen4ExpGDNPackedWindow.header,
            ensureRowContiguous: false)
    }()
    private static let stepReplayKernelPrefixFixedKeepOnePrefetch: MLXFast.MLXFastKernel? = {
        guard Qwen4ExpGDNPackedWindow.keepOneEnabled, Qwen4ExpGDNPackedWindow.fixedLayoutEnabled,
            let replay = deferredReplaySource(Qwen4ExpGDNPackedWindow.source(carry: true), packed: true),
            let one = Qwen4ExpGDNPackedWindow.keepOne(
                Qwen4ExpGDNPackedWindow.fixedLayout(Qwen4ExpGDNPackedWindow.laneSummed(replay)))
        else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_deferred_replay_packed_prefix_fixed"
                + (slidingConv ? "_sliding" : "") + "_keep1_prefetch",
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps", "prev_tape", "prev_gb", "PREV_KEEP", "pf_w",
            ],
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb", "pf_sink"],
            source: slcPrefetchPrologue + one,
            header: (slidingConv ? "#define QWEN4_SLIDING_CONV 1\n" : "")
                + Qwen4ExpGDNPackedWindow.header,
            ensureRowContiguous: false)
    }()

    private static func replayPrefetchTwin(_ chosen: MLXFast.MLXFastKernel) -> MLXFast.MLXFastKernel? {
        if chosen === stepReplayKernelPrefixFixedKeepOne { return stepReplayKernelPrefixFixedKeepOnePrefetch }
        if chosen === stepReplayKernelPrefixKeepOne { return stepReplayKernelPrefixKeepOnePrefetch }
        if chosen === stepReplayKernelPrefixFixed { return stepReplayKernelPrefixFixedPrefetch }
        if chosen === stepReplayKernelPrefix { return stepReplayKernelPrefixPrefetch }
        return nil
    }

    /// Eight rows as two four-row windows: only `state_final` (after step 8)
    /// is written to DRAM; `first.stateFinal` is a lazy `fold(keep: 4)` graph
    /// skipped from eager roots (`deferFinalSSM = true`).
    static func pairStep(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray, forcePrefetch: Bool? = nil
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
        let usePF = forcePrefetch ?? pairPrefetchSelected
        let o: [MLXArray]
        if usePF, let pfKernel = pairKernelPrefetch,
            let qout = gdn.outProj as? QuantizedLinear, qout.weight.nbytes == 8_388_608
        {
            let pfLaunch = cachedStepLaunch(
                for: StepLaunchKey(
                    kernel: ObjectIdentifier(pfKernel), keyHeads: hk, valueHeads: hv,
                    channels: channels, steps: 8, rowsPerSimdgroup: rps, prevKeep: 8)
            ) {
                pfKernel.prepare(
                    template: [
                        ("T", MLX.DType.bfloat16), ("HK", hk), ("HV", hv),
                        ("C", channels), ("S", 8), ("RPS", rps), ("PF_N", 524_288), ("PF_T", 8),
                    ],
                    grid: (1024, 1, hv + 8), threadGroup: (1024, 1, 1),
                    outputShapes: [
                        [1, 8, hv, 128], [1, 8, 3, channels], [1, hv, 128, 128],
                        [1, 8, 3, hv, 128], [1, 8, hv, 2], [8 * hv * 16], [1],
                    ],
                    outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .float32, .uint32])
            }
            let raw = pfLaunch([
                qkv, z, a, b, convState, gdn.conv1d.weight, ssm, gdn.aLog, gdn.dtBias,
                qScale.reshaped([1]), gdn.norm.weight,
                ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps), qout.weight,
            ])
            guard raw.count == 7 else { return nil }
            o = Array(raw[0 ..< 6])
        } else {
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
            let raw = launch([
                qkv, z, a, b, convState, gdn.conv1d.weight, ssm, gdn.aLog, gdn.dtBias,
                qScale.reshaped([1]), gdn.norm.weight,
                ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps),
            ])
            guard raw.count == 6 else { return nil }
            o = raw
        }
        let tapeA = o[3][0..., 0 ..< 4]
        let tapeGBA = o[4][0..., 0 ..< 4]
        let lazyMid = fold(base: ssm, tape: tapeA, tapeGB: tapeGBA, keep: 4, valueHeads: hv)
        let first = Step(
            normed: o[0][0..., 0 ..< 4], storedConv: o[1][0..., 0 ..< 4], stateFinal: lazyMid,
            tape: tapeA, tapeGB: tapeGBA, deferFinalSSM: true)
        let second = Step(
            normed: o[0][0..., 4 ..< 8], storedConv: o[1][0..., 4 ..< 8], stateFinal: o[2],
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
            if let qout = gdn.outProj as? QuantizedLinear, qout.weight.nbytes == 8_388_608 {
                let qkv = (MLXRandom.normal([1, 8, channels], key: MLXRandom.key(0x5052_0100)) * 0.5).asType(.bfloat16)
                let z = (MLXRandom.normal([1, 8, hv, 128], key: MLXRandom.key(0x5052_0101)) * 0.5).asType(.bfloat16)
                let a = (MLXRandom.normal([1, 8, hv], key: MLXRandom.key(0x5052_0102)) * 0.5).asType(.bfloat16)
                let b = (MLXRandom.normal([1, 8, hv], key: MLXRandom.key(0x5052_0103)) * 0.5).asType(.bfloat16)
                let conv = (MLXRandom.normal([1, 3, channels], key: MLXRandom.key(0x5052_0104)) * 0.5).asType(.bfloat16)
                let state = (MLXRandom.normal([1, hv, 128, 128], key: MLXRandom.key(0x5052_0105)) * 0.1).asType(.float32)
                try checkedEval([qkv, z, a, b, conv, state])
                if pairPrefetchFlag,
                    let base = pairStep(gdn, qkv: qkv, z: z, a: a, b: b, convState: conv, ssm: state, forcePrefetch: false),
                    let pf = pairStep(gdn, qkv: qkv, z: z, a: a, b: b, convState: conv, ssm: state, forcePrefetch: true),
                    bitEqual(base.first.outputs + base.second.outputs + [base.normedSums],
                             pf.first.outputs + pf.second.outputs + [pf.normedSums])
                {
                    let wonPF = (try? Qwen4ExpKernelChoice.preferAlternative(
                        "gdn pairStep 8-core SLC prefetch outProj", outputs: 1,
                        timeGraphConstruction: false, trials: 16, cutoff: 0.99
                    ) { alt, _ in
                        guard let st = pairStep(gdn, qkv: qkv, z: z, a: a, b: b, convState: conv, ssm: state, forcePrefetch: alt) else { return [] }
                        return [gdn.outProj(st.normed.reshaped(1, 8, -1))]
                    }) ?? false
                    pairPrefetchSelected = wonPF
                }
                if stepPrefetchFlag {
                    let qkv4 = qkv[0..., 0 ..< 4], z4 = z[0..., 0 ..< 4], a4 = a[0..., 0 ..< 4], b4 = b[0..., 0 ..< 4]
                    if let base = step(
                        qkv: qkv4, z: z4, a: a4, b: b4, convState: conv, convWeight: gdn.conv1d.weight, ssm: state,
                        aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                        keyHeads: gdn.numKHeads, valueHeads: hv, vec: true, packed: true, fusedLayout: false,
                        prefetchWeight: qout.weight, forcePrefetch: false),
                        let pf = step(
                            qkv: qkv4, z: z4, a: a4, b: b4, convState: conv, convWeight: gdn.conv1d.weight, ssm: state,
                            aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                            keyHeads: gdn.numKHeads, valueHeads: hv, vec: true, packed: true, fusedLayout: false,
                            prefetchWeight: qout.weight, forcePrefetch: true),
                        bitEqual(base.outputs, pf.outputs)
                    {
                        let wonStepPF = (try? Qwen4ExpKernelChoice.preferAlternative(
                            "gdn step 8-core SLC prefetch outProj", outputs: 1,
                            timeGraphConstruction: false, trials: 16, cutoff: 0.99
                        ) { alt, _ in
                            guard let st = step(
                                qkv: qkv4, z: z4, a: a4, b: b4, convState: conv, convWeight: gdn.conv1d.weight, ssm: state,
                                aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                                keyHeads: gdn.numKHeads, valueHeads: hv, vec: true, packed: true, fusedLayout: false,
                                prefetchWeight: qout.weight, forcePrefetch: alt) else { return [] }
                            return [gdn.outProj(st.normed.reshaped(1, 4, -1))]
                        }) ?? false
                        stepPrefetchSelected = wonStepPF
                    }
                }
                if replayPrefetchFlag {
                    let qkv4 = qkv[0..., 0 ..< 4], z4 = z[0..., 0 ..< 4], a4 = a[0..., 0 ..< 4], b4 = b[0..., 0 ..< 4]
                    let prevTape = (MLXRandom.normal([1, 2, 3, hv, 128], key: MLXRandom.key(0x5052_0201)) * 0.25).asType(.bfloat16)
                    let prevGB = (MLXRandom.normal([1, 2, hv, 2], key: MLXRandom.key(0x5052_0202)) * 0.25).asType(.float32)
                    try checkedEval([prevTape, prevGB])
                    if let base = stepWithPrevReplay(
                        qkv: qkv4, z: z4, a: a4, b: b4, convState: conv, convWeight: gdn.conv1d.weight, baseSSM: state,
                        prevTape: prevTape, prevTapeGB: prevGB, prevKeep: 1,
                        aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                        keyHeads: gdn.numKHeads, valueHeads: hv, vec: true, packed: true, fusedLayout: false,
                        prefetchWeight: qout.weight, forcePrefetch: false),
                        let pf = stepWithPrevReplay(
                            qkv: qkv4, z: z4, a: a4, b: b4, convState: conv, convWeight: gdn.conv1d.weight, baseSSM: state,
                            prevTape: prevTape, prevTapeGB: prevGB, prevKeep: 1,
                            aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                            keyHeads: gdn.numKHeads, valueHeads: hv, vec: true, packed: true, fusedLayout: false,
                            prefetchWeight: qout.weight, forcePrefetch: true),
                        bitEqual(base.outputs, pf.outputs)
                    {
                        let wonRepPF = (try? Qwen4ExpKernelChoice.preferAlternative(
                            "gdn replay 8-core SLC prefetch outProj", outputs: 1,
                            timeGraphConstruction: false, trials: 16, cutoff: 0.99
                        ) { alt, _ in
                            guard let st = stepWithPrevReplay(
                                qkv: qkv4, z: z4, a: a4, b: b4, convState: conv, convWeight: gdn.conv1d.weight, baseSSM: state,
                                prevTape: prevTape, prevTapeGB: prevGB, prevKeep: 1,
                                aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                                keyHeads: gdn.numKHeads, valueHeads: hv, vec: true, packed: true, fusedLayout: false,
                                prefetchWeight: qout.weight, forcePrefetch: alt) else { return [] }
                            return [gdn.outProj(st.normed.reshaped(1, 4, -1))]
                        }) ?? false
                        replayPrefetchSelected = wonRepPF
                    }
                }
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

    /// The keep-1 twin against the stock packed carry step on the same inputs: all five
    /// outputs, bit for bit, for every given base state.
    private static func keepOneMatches(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        conv: MLXArray, states: [MLXArray], scale: MLXArray, previous: Step
    ) -> Bool {
        var stock = [MLXArray](), twin = [MLXArray]()
        for state in states {
            func run(_ one: Bool) -> Step? {
                $keepOneProbe.withValue(one) {
                    stepWithPrevReplay(
                        qkv: qkv, z: z, a: a, b: b, convState: conv,
                        convWeight: gdn.conv1d.weight, baseSSM: state,
                        prevTape: previous.tape, prevTapeGB: previous.tapeGB, prevKeep: 1,
                        aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: scale,
                        normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                        keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads, vec: true, packed: true)
                }
            }
            guard let s = run(false), let t = run(true) else { return false }
            stock += s.outputs
            twin += t.outputs
        }
        return bitEqual(stock, twin)
    }

    /// The fixed layout's keep-1 twin against the stock carry step: the twin reads q/k/v, z, b and a as views of
    /// one fused [1, S, 12352] row cut as `projectInputs` cuts them (as `preferPacked` probes the fixed layout),
    /// the stock step reads the same values from the separate arrays. All five outputs, bit for bit, per state.
    private static func keepOneFixedMatches(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        conv: MLXArray, states: [MLXArray], scale: MLXArray, previous: Step
    ) -> Bool {
        let s = qkv.dim(1), c = qkv.dim(2), hv = gdn.numVHeads
        let end = c + hv * 128
        let projection = concatenated([qkv, z.reshaped(1, s, hv * 128), b, a], axis: 2)
        let qkvView = projection[0..., 0..., 0 ..< c]
        let zView = projection[0..., 0..., c ..< end].reshaped(1, s, hv, 128)
        let bView = projection[0..., 0..., end ..< (end + hv)]
        let aView = projection[0..., 0..., (end + hv) ..< (end + 2 * hv)]
        var stock = [MLXArray](), twin = [MLXArray]()
        for state in states {
            func run(_ fixed: Bool) -> Step? {
                $keepOneProbe.withValue(fixed) {
                    stepWithPrevReplay(
                        qkv: fixed ? qkvView : qkv, z: fixed ? zView : z, a: fixed ? aView : a,
                        b: fixed ? bView : b, convState: conv,
                        convWeight: gdn.conv1d.weight, baseSSM: state,
                        prevTape: previous.tape, prevTapeGB: previous.tapeGB, prevKeep: 1,
                        aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: scale,
                        normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                        keyHeads: gdn.numKHeads, valueHeads: hv, vec: true, packed: true,
                        fusedLayout: fixed, fixedProbe: fixed)
                }
            }
            guard let s = run(false), let t = run(true) else { return false }
            stock += s.outputs
            twin += t.outputs
        }
        return bitEqual(stock, twin)
    }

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

            // `fixed`: the same packed step on the fixed decode layout. These views are cut
            // from one fused [1, S, 12352] row exactly as `projectInputs` cuts them.
            func run(_ packed: Bool, _ i: Int, fixed: Bool = false) -> Step? {
                guard states.indices.contains(i) else { return nil }
                if let previous {
                    return stepWithPrevReplay(
                        qkv: qkvView, z: zView, a: aView, b: bView, convState: conv,
                        convWeight: gdn.conv1d.weight, baseSSM: states[i],
                        prevTape: previous.tape, prevTapeGB: previous.tapeGB, prevKeep: keep,
                        aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: scale,
                        normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                        keyHeads: gdn.numKHeads, valueHeads: hv, vec: true, packed: packed,
                        fusedLayout: fixed, fixedProbe: fixed)
                }
                return step(
                    qkv: qkvView, z: zView, a: aView, b: bView, convState: conv,
                    convWeight: gdn.conv1d.weight, ssm: states[i], aLog: gdn.aLog,
                    dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                    eps: gdn.norm.eps, keyHeads: gdn.numKHeads, valueHeads: hv,
                    vec: true, packed: packed, fusedLayout: fixed, fixedProbe: fixed)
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
                // Fixed layout: every packed form compared bit for bit (all outputs, every
                // state) before it may serve; this also builds its pipelines at load.
                if Qwen4ExpGDNPackedWindow.fixedLayoutEnabled {
                    var stock = [MLXArray](), fixed = [MLXArray]()
                    for i in states.indices {
                        guard let p = run(true, i), let f = run(true, i, fixed: true) else {
                            Qwen4ExpGDNPackedWindow.noteFixedCheck(false); break
                        }
                        stock += p.outputs
                        fixed += f.outputs
                    }
                    if stock.count == fixed.count, !stock.isEmpty {
                        let same = bitEqual(stock, fixed)
                        Qwen4ExpGDNPackedWindow.noteFixedCheck(same)
                    }
                }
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
                            if prevKeep == 1, Qwen4ExpGDNPackedWindow.keepOneEnabled,
                                Qwen4ExpGDNPackedWindow.canCarry(steps: s, previous: 1)
                            {
                                noteKeepOne(keepOneMatches(
                                    gdn, qkv: qkv2, z: z2, a: a2, b: b2, conv: conv2,
                                    states: [basePrev, foldedBase, fusedStep.stateFinal],
                                    scale: scale, previous: prevStep))
                                if Qwen4ExpGDNPackedWindow.fixedLayoutEnabled {
                                    noteKeepOneFixed(keepOneFixedMatches(
                                        gdn, qkv: qkv2, z: z2, a: a2, b: b2, conv: conv2,
                                        states: [basePrev, foldedBase, fusedStep.stateFinal],
                                        scale: scale, previous: prevStep))
                                }
                            }
                        }
                    }
                    if !replayOK { break }
                }
            } else {
                replayOK = false
            }
        }
        if fusedReplayEnabled && !replayOK { packed.removeAll() }
        let pairOK = ordinaryOK && probePacked && pairEnabled
            && Qwen4ExpCopyPrefix.adjacentLayers > 0 && pairSelfCheck(gdn)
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
        Qwen4ExpGDNDeferred.prepareFoldSplit(valueHeads: gdn.numVHeads)
        Qwen4ExpGDNDeferred.prepareQuadFold(valueHeads: gdn.numVHeads)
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
        let apart = projected == nil ? projectInputsApart(projectionInput) : nil
        let (qkv, z, b, a) = projected ?? apart?.whole ?? projectInputs(projectionInput, B: B, S: S)
        // q/k/v, a and b are row views of the fused projection only on this path.
        // Checked only with the fixed layout asked for: otherwise no extra host work per call.
        let fusedLayout = Qwen4ExpGDNPackedWindow.fixedLayoutEnabled
            && projected == nil && apart == nil && prepareFusedInputProjection()
            && keyDim * 2 + valueDim * 2 + 2 * numVHeads == 12352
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
            func replay(_ packed: Bool) -> Qwen4ExpGDNDeferred.Step? {
                Qwen4ExpGDNDeferred.stepWithPrevReplay(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, baseSSM: pending.base,
                    prevTape: pending.tape, prevTapeGB: pending.tapeGB, prevKeep: pending.keep,
                    aLog: aLog, dtBias: dtBias, qScale: qScale,
                    normWeight: norm.weight, eps: norm.eps, keyHeads: numKHeads,
                    valueHeads: numVHeads, vec: vec, packed: packed, fusedLayout: fusedLayout,
                    prefetchWeight: (outProj as? QuantizedLinear)?.weight)
            }
            if options.packed.contains(pending.keep) { fused = replay(true) }
            if fused == nil { fused = replay(false) }
        }
        // A replay guard miss must use the committed lazy fold for both step and commit.
        let pending = fused == nil ? nil : candidate
        var wideSums: MLXArray?
        if fused == nil, vec,
            let wide = Qwen4ExpGDNDeferred.wideStep(
                self, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssmOf(), apart: apart?.channels)
        {
            fused = wide.step
            wideSums = wide.normedSums
        }
        if fused == nil, S > 16 { return nil }
        if fused == nil {
            func ordinary(_ packed: Bool) -> Qwen4ExpGDNDeferred.Step? {
                Qwen4ExpGDNDeferred.step(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, ssm: ssmOf(), aLog: aLog, dtBias: dtBias,
                    qScale: qScale, normWeight: norm.weight, eps: norm.eps,
                    keyHeads: numKHeads, valueHeads: numVHeads, vec: vec, packed: packed,
                    fusedLayout: fusedLayout,
                    prefetchWeight: (outProj as? QuantizedLinear)?.weight)
            }
            if options.packed.contains(0) { fused = ordinary(true) }
            if fused == nil { fused = ordinary(false) }
        }
        guard let fused else { return nil }
        let replayConv = fused.replayConv
        let sliding = fused.sliding
        let convStack = sliding ? fused.storedConv
            : fused.storedConv.reshaped(replayConv == nil ? S : 1, convKernelSize - 1, convDim)
        let finalConv = sliding ? convStack[0..., (S - 1) ..< (S + 2), 0...]
            : (replayConv == nil ? convStack[(S - 1) ..< S] : convStack)
        let tape = fused.tape
        let tapeGB = fused.tapeGB
        let carried = pending != nil && tape.dim(1) > S
        let valueHeads = numVHeads
        let pairBase = fused.pairBase
        let deferSSM = fused.deferFinalSSM
        let kept = pairBase.map { [convStack, $0.tape8, $0.tapeGB8] } ?? [convStack, tape, tapeGB]
        let convRoots = replayConv?.roots ?? []
        // Charge the projection's entire backing row, including z and both
        // gate scalars per head. The input is normally a slice of this row.
        // With an array of its own z is not kept.
        let backing = replayConv == nil ? 0 : S * (numVHeads * ((replayConv?.rest == nil ? headVDim : 0) + 2)) * 2
        let materialized = (deferSSM ? kept : [fused.stateFinal] + kept).reduce(
            convRoots.reduce(backing) { $0 + $1.nbytes }
        ) {
            $0 + $1.nbytes
        }
        let replayRoots: [MLXArray] =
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
        let strictRoots = convRoots.isEmpty ? replayRoots : replayRoots + convRoots
        let strictBytes = strictRoots.reduce(prefixBytes + unbuiltBytes + backing) { $0 + $1.nbytes }
        let fullRetainedRoots = deferSSM ? strictRoots : [convStack]
        let fullRetainedBytes = deferSSM ? strictBytes : convStack.nbytes
        do {
            try recurrentState[0].stagePrefixReplay(
                modelLayerIndex: modelLayerIndex, positions: S,
                finalConv: finalConv, finalSSM: fused.stateFinal,
                materializedByteCount: materialized, evaluationRoots: kept,
                strictReplayRetainedByteCount: strictBytes,
                strictReplayRetainedRoots: strictRoots,
                fullAcceptanceRetainedByteCount: fullRetainedBytes,
                fullAcceptanceRetainedRoots: fullRetainedRoots,
                deferFinalSSM: deferSSM,
                replay: { keep in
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
                        // A concatenation is already dense from offset 0. `contiguous` would only
                        // copy it again when its buffer came back from the cache with more than
                        // 16 KB to spare (as for the replay tape, `tapeInPlace`).
                        let joinedTape = concatenated([pending.tape[0..., 0 ..< pending.keep], tape], axis: 1)
                        let joinedGB = concatenated([pending.tapeGB[0..., 0 ..< pending.keep], tapeGB], axis: 1)
                        let combinedTape = carried ? tape : (Qwen4ExpGDNDeferred.joinInPlace ? joinedTape : contiguous(joinedTape))
                        let combinedGB = carried ? tapeGB : (Qwen4ExpGDNDeferred.joinInPlace ? joinedGB : contiguous(joinedGB))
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
                            Qwen4ExpGDNDeferred.fold(
                                base: base, tape: tape, tapeGB: tapeGB, keep: keep,
                                valueHeads: valueHeads)
                        }
                        if useFusedReplay, keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep {
                            nextReplay = .init(
                                base: base, tape: tape, tapeGB: tapeGB, keep: keep)
                        }
                    }
                    let conv = sliding ? convStack[0..., (keep - 1) ..< (keep + 2), 0...]
                        : (replayConv?.prefix(keep) ?? convStack[(keep - 1) ..< keep])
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
            anchor: apart?.channels.qk ?? qkv)
        if qwen4NarrowTile,
            let narrow = Qwen4ExpNarrowProjection.apply(
                outProj, projectionOutInput, role: .outProjection)
        {
            return narrow
        }
        // wideStep has already checked these groups of eight values against
        // referenceLaneSums when qualifying this width.
        if let wideSums, S >= 24, B == 1, Qwen4ExpWideWindow.rows >= 16,
            let y = Qwen4ExpWideWindow.applyWideQ8(outProj, projectionOutInput, plain: true, sums: wideSums)
        { return y }
        return Qwen4ExpAffineQMM.apply(outProj, projectionOutInput, tile: qwen4Tile ? true : nil)
    }
}
