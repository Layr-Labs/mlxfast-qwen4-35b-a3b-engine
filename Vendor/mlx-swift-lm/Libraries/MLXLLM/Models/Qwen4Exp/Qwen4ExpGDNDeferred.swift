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
        let deltaTape: Bool
    }

    nonisolated(unsafe) private static var selection: Selection?
    static var verified: Bool { lock.withLock { selection != nil } }
    static var fusedReplayVerified: Bool { lock.withLock { selection?.replay == true } }
    static var deltaTapeVerified: Bool { lock.withLock { selection?.deltaTape == true } }
    static var packedCount: Int {
        lock.withLock { selection?.packed.values.reduce(0) { $0 + $1.count } ?? 0 }
    }

    fileprivate static func options(hk: Int, hv: Int, channels: Int, steps: Int)
        -> (replay: Bool, packed: Set<Int>, deltaTape: Bool)
    {
        let key = ReplayKey(hk: hk, hv: hv, channels: channels,
            rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup)
        return lock.withLock {
            guard let selection, selection.key == key else { return (false, [], false) }
            return (
                selection.replay && (2 ... 8).contains(steps),
                selection.packed[steps] ?? [],
                selection.deltaTape
            )
        }
    }

    /// Kill: `DARKBLOOM_QWEN4_GDN_FUSED_REPLAY=0`.
    static let fusedReplayEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FUSED_REPLAY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Kill: `DARKBLOOM_QWEN4_GDN_DELTA_TAPE=0`.
    static let deltaTapeEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_DELTA_TAPE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static func forceDeltaTapeForTesting(_ value: Bool) {
        lock.withLock {
            guard let cur = selection else { return }
            selection = Selection(
                key: cur.key, replay: cur.replay, packed: cur.packed, deltaTape: value)
        }
    }

    /// Maximum cumulative previous accepted steps replayed in registers inside
    /// `stepWithPrevReplay` before materializing a standalone `fold` flush.
    static let maxFusedReplayKeep = 6

    /// One mode for every recurrent layer of a verify transaction.
    static func active(positions: Int) -> Bool {
        enabledByEnvironment && verified && positions >= 2 && positions <= 16
    }

    // MARK: kernels

    struct Step {
        let normed: MLXArray
        /// [1, S, 3, C]
        let convStack: MLXArray
        /// [1, HV, 128, 128] fp32: the state after the last position.
        let stateFinal: MLXArray
        /// [1, P+S, 3, HV, 128] bf16 (`.qkv`: q, k, v) or uint16
        /// (`.kDeltaFP32`: plane 0 = fp32 delta[0..63], plane 1 = bf16 k,
        /// plane 2 = fp32 delta[64..127]).
        let tape: MLXArray
        /// [1, P+S, HV, 2] fp32: decay, beta.
        let tapeGB: MLXArray
        let tapeFormat: CBv2RecurrentLayerState.PendingReplay.TapeFormat

        var outputs: [MLXArray] { [normed, convStack, stateFinal, tape, tapeGB] }
    }

    static func deferredSource(vec: Bool, deltaTape: Bool = false) -> String? {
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
        let tapeWrite: String
        if deltaTape {
            tapeWrite = """
                {
                  // Delta tape: write only K to plane 1 up front; planes 0 and 2
                  // receive exact FP32 update deltas during the recurrence below.
                  const uint tid = sg * 32u + lane;
                  for (uint e = tid; e < uint(S * D); e += 32u * NSG) {
                    const uint s_ = e / uint(D);
                    const uint d_ = e % uint(D);
                    const size_t o = (size_t(bb) * S + s_) * 3 * HV * D + size_t(hv) * D + d_;
                    tape[o + size_t(HV) * D] = as_type<uint16_t>(tk[e]);
                  }
                  if (tid < uint(S)) {
                    const size_t o = ((size_t(bb) * S + tid) * HV + hv) * 2;
                    tape_gb[o] = tg_g[tid];
                    tape_gb[o + 1] = tg_beta[tid];
                  }
                }

                """
        } else {
            tapeWrite = """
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
        }
        out = out.replacingOccurrences(of: anchor, with: tapeWrite + anchor)
        if deltaTape {
            let deltaAnchor = "auto delta = (tv[s * D + dv_idx] - kv_mem[r]) * beta_v;"
            guard out.components(separatedBy: deltaAnchor).count == 2 else { return nil }
            let storeDelta = """
                auto delta = (tv[s * D + dv_idx] - kv_mem[r]) * beta_v;
                              if (lane == 0) {
                                const uint plane = dv_idx < 64u ? 0u : 2u;
                                device float* dp = (device float*)(
                                    tape + (((size_t(bb) * S + size_t(s)) * 3u + plane) * HV + hv) * D);
                                dp[dv_idx & 63u] = delta;
                              }
                """
            out = out.replacingOccurrences(of: deltaAnchor, with: storeDelta)
        }
        return out
    }

    private static func makeStepKernel(
        vec: Bool, replay: Bool = false, packed: Bool = false, carry: Bool = false,
        deltaTape: Bool = false
    ) -> MLXFast.MLXFastKernel? {
        let source = packed
            ? Qwen4ExpGDNPackedWindow.source(carry: carry, deltaTape: deltaTape)
            : deferredSource(vec: vec, deltaTape: deltaTape)
        guard let source,
            let src = replay
                ? deferredReplaySource(source, packed: packed, deltaTape: deltaTape) : source
        else { return nil }
        let suffix =
            (packed ? (carry ? "_packed_prefix" : "_packed") : (vec ? "_vec" : ""))
            + (deltaTape ? "_delta" : "")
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

    private static let stepKernelDelta = makeStepKernel(vec: false, deltaTape: true)
    private static let stepKernelVecDelta = makeStepKernel(vec: true, deltaTape: true)
    private static let stepKernelPackedDelta = makeStepKernel(
        vec: true, packed: true, deltaTape: true)
    private static let stepReplayKernelDelta = makeStepKernel(
        vec: false, replay: true, deltaTape: true)
    private static let stepReplayKernelVecDelta = makeStepKernel(
        vec: true, replay: true, deltaTape: true)
    private static let stepReplayKernelPackedDelta = makeStepKernel(
        vec: true, replay: true, packed: true, deltaTape: true)
    private static let stepReplayKernelPrefixDelta = makeStepKernel(
        vec: true, replay: true, packed: true, carry: true, deltaTape: true)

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

    // Room for both QKV and delta-tape ordinary, replay and packed descriptors.
    private static let stepLaunchCacheLimit = 192
    private static let foldLaunchCacheLimit = 128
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

    static func deferredReplaySource(_ source: String, packed: Bool, deltaTape: Bool = false)
        -> String?
    {
        let anchor = packed
            ? "threadgroup_barrier(mem_flags::mem_threadgroup); // inputs ready"
            : "for (int s = 0; s < S; ++s) {"
        guard source.components(separatedBy: anchor).count == 2 else { return nil }
        let row = packed ? "sg * RPS + uint(r)" : "sg + NSG * uint(r)"
        let replayLoop: String
        if deltaTape {
            let deltaLoad: String =
                packed
                ? """
                  const float4 saved_deltas = *(const device float4*)(
                      (sg < 16u ? d_lo : d_hi) + (sg & 15u) * 4u);
                  for (int r = 0; r < RPS; ++r) {
                    const float saved_delta = saved_deltas[r];
                """
                : """
                  for (int r = 0; r < RPS; ++r) {
                    const uint dv_idx = \(row);
                    const float saved_delta = dv_idx < 64u ? d_lo[dv_idx] : d_hi[dv_idx - 64u];
                """
            replayLoop = """
                // Fused previous-round FP32 delta-tape replay in registers:
                // skips kv_mem dot product and SIMD reduction while keeping the
                // exact decay contraction restriction and FP32 state update.
                for (int ps = 0; ps < PREV_KEEP; ++ps) {
                  const float g_v = prev_gb[(size_t(ps) * HV + hv) * 2];
                  const device T* k_ = (const device T*)(
                      prev_tape + ((size_t(ps) * 3u + 1u) * HV + hv) * D);
                  const device float* d_lo = (const device float*)(
                      prev_tape + ((size_t(ps) * 3u + 0u) * HV + hv) * D);
                  const device float* d_hi = (const device float*)(
                      prev_tape + ((size_t(ps) * 3u + 2u) * HV + hv) * D);
                  const device T* keys = k_ + 4 * dk_idx;
                  T k_reg[4];
                  if ((reinterpret_cast<ulong>(keys) & 7ul) == 0) {
                    const metal::vec<T, 4> kv = *(const device metal::vec<T, 4>*)keys;
                    for (int i = 0; i < 4; ++i) k_reg[i] = kv[i];
                  } else {
                    for (int i = 0; i < 4; ++i) k_reg[i] = keys[i];
                  }
                \(deltaLoad)
                    {
                      #pragma clang fp reassociate(off)
                      #pragma clang fp contract(off)
                      for (int i = 0; i < n_per_t; ++i) {
                        state[r][i] = state[r][i] * g_v;
                      }
                    }
                    for (int i = 0; i < n_per_t; ++i) {
                      state[r][i] = state[r][i] + k_reg[i] * saved_delta;
                    }
                  }
                }
                """
        } else {
            replayLoop = """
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
        }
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
        packed: Bool = false, deltaTape: Bool = false
    ) -> Step? {
        let expectedTapeDType: DType = deltaTape ? .uint16 : .bfloat16
        guard prevKeep >= 1, prevKeep <= maxFusedReplayKeep,
            qkv.ndim == 3, qkv.dim(0) == 1, convState.ndim == 3,
            convState.dtype == .bfloat16, convState.dim(0) == 1,
            convState.dim(2) == qkv.dim(2), convState.dim(1) == 3,
            baseSSM.shape == [1, valueHeads, 128, 128], baseSSM.dtype == .float32,
            prevTape.ndim == 5, prevTape.dim(0) == 1, prevTape.dim(1) >= prevKeep,
            prevTape.dim(2) == 3, prevTape.dim(3) == valueHeads, prevTape.dim(4) == 128,
            prevTape.dtype == expectedTapeDType,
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
        let selectedKernel: MLXFast.MLXFastKernel?
        if deltaTape {
            selectedKernel = usePacked
                ? (carry ? stepReplayKernelPrefixDelta : stepReplayKernelPackedDelta)
                : (vec ? stepReplayKernelVecDelta : stepReplayKernelDelta)
        } else {
            selectedKernel = usePacked
                ? (carry ? stepReplayKernelPrefix : stepReplayKernelPacked)
                : (vec ? stepReplayKernelVec : stepReplayKernel)
        }
        guard let kernel = selectedKernel else { return nil }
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
                outputDTypes: [.bfloat16, .bfloat16, .float32, expectedTapeDType, .float32])
        }
        var inputs = [
            qkv, z, a, b, convState, convWeight, baseSSM, aLog, dtBias, qScale.reshaped([1]),
            normWeight, epsilon, contiguous(prevTape), contiguous(prevTapeGB),
        ]
        if usePacked { inputs.append(keepScalars[prevKeep - 1]) }
        let o = launch(inputs)
        guard o.count == 5 else { return nil }
        return Step(
            normed: o[0], convStack: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4],
            tapeFormat: deltaTape ? .kDeltaFP32 : .qkv)
    }

    /// B == 1 verify window with the deferred state; nil where not covered.
    static func step(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, ssm: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int, vec: Bool,
        packed: Bool = false, deltaTape: Bool = false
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
        let selectedKernel: MLXFast.MLXFastKernel? =
            deltaTape
            ? (usePacked ? stepKernelPackedDelta : (vec ? stepKernelVecDelta : stepKernelDelta))
            : (usePacked ? stepKernelPacked : (vec ? stepKernelVec : stepKernel))
        guard let kernel = selectedKernel else { return nil }
        let tapeDType: DType = deltaTape ? .uint16 : .bfloat16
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
                outputDTypes: [.bfloat16, .bfloat16, .float32, tapeDType, .float32])
        }
        let o = launch([
            qkv, z, a, b, convState, convWeight, ssm, aLog, dtBias, qScale.reshaped([1]),
            normWeight, epsilon,
        ])
        guard o.count == 5 else { return nil }
        return Step(
            normed: o[0], convStack: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4],
            tapeFormat: deltaTape ? .kDeltaFP32 : .qkv)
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

    private static let foldDeltaKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_replay_fold_delta",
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
              const device T* k_ = (const device T*)(
                  tape + ((size_t(s) * 3u + 1u) * HV + hv) * D);
              const device float* d_lo = (const device float*)(
                  tape + ((size_t(s) * 3u + 0u) * HV + hv) * D);
              const device float* d_hi = (const device float*)(
                  tape + ((size_t(s) * 3u + 2u) * HV + hv) * D);
              for (int r = 0; r < RPS; ++r) {
                const uint dv_idx = sg + NSG * uint(r);
                const float saved_delta = dv_idx < 64u ? d_lo[dv_idx] : d_hi[dv_idx - 64u];
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  for (int i = 0; i < n_per_t; ++i) {
                    state[r][i] = state[r][i] * g_v;
                  }
                }
                for (int i = 0; i < n_per_t; ++i) {
                  auto s_idx = n_per_t * dk_idx + i;
                  state[r][i] = state[r][i] + k_[s_idx] * saved_delta;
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

    private static let foldDeltaVecKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_replay_fold_delta_vec",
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
              const device T* k_ = (const device T*)(
                  tape + ((size_t(s) * 3u + 1u) * HV + hv) * D);
              const device float* d_lo = (const device float*)(
                  tape + ((size_t(s) * 3u + 0u) * HV + hv) * D);
              const device float* d_hi = (const device float*)(
                  tape + ((size_t(s) * 3u + 2u) * HV + hv) * D);
              const device T* keys = k_ + 4 * dk_idx;
              T k_reg[4];
              if ((reinterpret_cast<ulong>(keys) & 7ul) == 0) {
                const metal::vec<T, 4> kv = *(const device metal::vec<T, 4>*)keys;
                for (int i = 0; i < 4; ++i) k_reg[i] = kv[i];
              } else {
                for (int i = 0; i < 4; ++i) k_reg[i] = keys[i];
              }
              for (int r = 0; r < RPS; ++r) {
                const uint dv_idx = sg + NSG * uint(r);
                const float saved_delta = dv_idx < 64u ? d_lo[dv_idx] : d_hi[dv_idx - 64u];
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  for (int i = 0; i < n_per_t; ++i) {
                    state[r][i] = state[r][i] * g_v;
                  }
                }
                for (int i = 0; i < n_per_t; ++i) {
                  state[r][i] = state[r][i] + k_reg[i] * saved_delta;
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
        base: MLXArray, tape: MLXArray, tapeGB: MLXArray, keep: Int, valueHeads: Int,
        tapeFormat: CBv2RecurrentLayerState.PendingReplay.TapeFormat = .qkv
    ) -> MLXArray {
        let rps = foldRPS
        let k: MLXFast.MLXFastKernel
        switch tapeFormat {
        case .qkv:
            precondition(tape.dtype == .bfloat16, "qkv fold received non-bfloat16 tape")
            k = foldVecEnabled ? foldVecKernel : foldKernel
        case .kDeltaFP32:
            precondition(tape.dtype == .uint16, "delta-tape fold received non-uint16 tape")
            k = foldVecEnabled ? foldDeltaVecKernel : foldDeltaKernel
        }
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
        var deltaTapeOK = false
        if ordinaryOK, replayOK, deltaTapeEnabled {
            deltaTapeOK = qualifyDeltaTape(
                gdn, scale: scale, vectorState: vectorState, packed: packed,
                probePacked: probePacked)
        }
        lock.withLock {
            selection =
                ordinaryOK
                ? Selection(key: key, replay: replayOK, packed: packed, deltaTape: deltaTapeOK)
                : nil
        }
        return (checked, failed)
    }

    /// 0-ULP bit-check (step + fold + carried/non-carried replay + overflow)
    /// and 24-pair timing qualification for FP32 GDN delta tapes, including a
    /// full-accept producer non-regression veto.
    private static func qualifyDeltaTape(
        _ gdn: Qwen35GatedDeltaNet, scale: MLXArray, vectorState: Bool,
        packed: [Int: Set<Int>], probePacked: Bool
    ) -> Bool {
        let hv = gdn.numVHeads
        let hk = gdn.numKHeads
        let channels = gdn.convDim
        return (try? withError { error -> Bool in
            // 1. Verify step + standalone fold for S = 2...8 (non-packed & packed).
            for s in 2 ... 8 {
                let seed = UInt64(0x4445_4C54 + s * 16)
                func rnd(_ shape: [Int], _ k: UInt64, _ mul: Float = 1) -> MLXArray {
                    (MLXRandom.normal(shape, key: MLXRandom.key(seed &+ k)) * mul)
                }
                let qkv = rnd([1, s, channels], 1).asType(.bfloat16)
                let z = rnd([1, s, hv, 128], 2).asType(.bfloat16)
                let a = rnd([1, s, hv], 3).asType(.bfloat16)
                let b = rnd([1, s, hv], 4).asType(.bfloat16)
                let conv = rnd([1, 3, channels], 5).asType(.bfloat16)
                let base = rnd([1, hv, 128, 128], 6, 0.1).asType(.float32)
                eval(qkv, z, a, b, conv, base)
                guard let ref = step(
                    qkv: qkv, z: z, a: a, b: b, convState: conv,
                    convWeight: gdn.conv1d.weight, ssm: base, aLog: gdn.aLog,
                    dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                    eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: vectorState,
                    packed: false, deltaTape: false)
                else { return false }
                let modes: [Bool] = (probePacked && s <= 4) ? [false, true] : [false]
                for usePacked in modes {
                    guard let got = step(
                        qkv: qkv, z: z, a: a, b: b, convState: conv,
                        convWeight: gdn.conv1d.weight, ssm: base, aLog: gdn.aLog,
                        dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                        eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: vectorState,
                        packed: usePacked, deltaTape: true)
                    else { return false }
                    var expected = [ref.normed, ref.convStack, ref.stateFinal]
                    var actual = [got.normed, got.convStack, got.stateFinal]
                    for keep in 1 ..< s {
                        expected.append(
                            fold(
                                base: base, tape: ref.tape, tapeGB: ref.tapeGB, keep: keep,
                                valueHeads: hv, tapeFormat: .qkv))
                        actual.append(
                            fold(
                                base: base, tape: got.tape, tapeGB: got.tapeGB, keep: keep,
                                valueHeads: hv, tapeFormat: .kDeltaFP32))
                    }
                    try error.check()
                    guard bitEqual(expected, actual) else { return false }
                }
            }

            // 2. Verify fused replay across keep = 1...6, carried + non-carried
            //    + chained fold + overflow standalone fold.
            let qkvPrev = MLXRandom.normal([1, 6, channels], key: MLXRandom.key(0x7D01)).asType(.bfloat16)
            let zPrev = MLXRandom.normal([1, 6, hv, 128], key: MLXRandom.key(0x7D02)).asType(.bfloat16)
            let aPrev = MLXRandom.normal([1, 6, hv], key: MLXRandom.key(0x7D03)).asType(.bfloat16)
            let bPrev = MLXRandom.normal([1, 6, hv], key: MLXRandom.key(0x7D04)).asType(.bfloat16)
            let convPrev = MLXRandom.normal([1, 3, channels], key: MLXRandom.key(0x7D05)).asType(.bfloat16)
            let basePrev = (MLXRandom.normal([1, hv, 128, 128], key: MLXRandom.key(0x7D06)) * 0.1)
                .asType(.float32)
            eval(qkvPrev, zPrev, aPrev, bPrev, convPrev, basePrev)
            guard let prevQKV = step(
                qkv: qkvPrev, z: zPrev, a: aPrev, b: bPrev, convState: convPrev,
                convWeight: gdn.conv1d.weight, ssm: basePrev, aLog: gdn.aLog,
                dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: true,
                packed: false, deltaTape: false),
                let prevDelta = step(
                    qkv: qkvPrev, z: zPrev, a: aPrev, b: bPrev, convState: convPrev,
                    convWeight: gdn.conv1d.weight, ssm: basePrev, aLog: gdn.aLog,
                    dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                    eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: true,
                    packed: false, deltaTape: true)
            else { return false }
            try checkedEval(prevQKV.outputs + prevDelta.outputs)

            var timedInputs: (qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray, conv: MLXArray, states: [MLXArray])?
            for s in 2 ... 4 {
                let qkv2 = MLXRandom.normal([1, s, channels], key: MLXRandom.key(UInt64(0x7E00 + s))).asType(.bfloat16)
                let z2 = MLXRandom.normal([1, s, hv, 128], key: MLXRandom.key(UInt64(0x7E10 + s))).asType(.bfloat16)
                let a2 = MLXRandom.normal([1, s, hv], key: MLXRandom.key(UInt64(0x7E20 + s))).asType(.bfloat16)
                let b2 = MLXRandom.normal([1, s, hv], key: MLXRandom.key(UInt64(0x7E30 + s))).asType(.bfloat16)
                eval(qkv2, z2, a2, b2)
                for prevKeep in 1 ... maxFusedReplayKeep {
                    let conv2 = prevQKV.convStack[0..., (prevKeep - 1) ..< prevKeep]
                        .reshaped(1, 3, channels)
                    let foldedBase = fold(
                        base: basePrev, tape: prevQKV.tape, tapeGB: prevQKV.tapeGB,
                        keep: prevKeep, valueHeads: hv, tapeFormat: .qkv)
                    guard let refStep = step(
                        qkv: qkv2, z: z2, a: a2, b: b2, convState: conv2,
                        convWeight: gdn.conv1d.weight, ssm: foldedBase, aLog: gdn.aLog,
                        dtBias: gdn.dtBias, qScale: scale, normWeight: gdn.norm.weight,
                        eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: true,
                        packed: false, deltaTape: false)
                    else { return false }
                    let modes: [Bool] = probePacked ? [false, true] : [false]
                    for usePacked in modes {
                        guard let gotStep = stepWithPrevReplay(
                            qkv: qkv2, z: z2, a: a2, b: b2, convState: conv2,
                            convWeight: gdn.conv1d.weight, baseSSM: basePrev,
                            prevTape: prevDelta.tape, prevTapeGB: prevDelta.tapeGB,
                            prevKeep: prevKeep, aLog: gdn.aLog, dtBias: gdn.dtBias,
                            qScale: scale, normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                            keyHeads: hk, valueHeads: hv, vec: true,
                            packed: usePacked, deltaTape: true)
                        else { return false }
                        let carried = usePacked && Qwen4ExpGDNPackedWindow.canCarry(
                            steps: s, previous: prevKeep)
                        var expected = [refStep.normed, refStep.convStack, refStep.stateFinal]
                        var actual = [gotStep.normed, gotStep.convStack, gotStep.stateFinal]
                        for nextKeep in 1 ..< s {
                            expected.append(
                                fold(
                                    base: foldedBase, tape: refStep.tape, tapeGB: refStep.tapeGB,
                                    keep: nextKeep, valueHeads: hv, tapeFormat: .qkv))
                            if prevKeep + nextKeep <= maxFusedReplayKeep {
                                let combTape = carried ? gotStep.tape : contiguous(
                                    concatenated(
                                        [prevDelta.tape[0..., 0 ..< prevKeep], gotStep.tape],
                                        axis: 1))
                                let combGB = carried ? gotStep.tapeGB : contiguous(
                                    concatenated(
                                        [prevDelta.tapeGB[0..., 0 ..< prevKeep], gotStep.tapeGB],
                                        axis: 1))
                                actual.append(
                                    fold(
                                        base: basePrev, tape: combTape, tapeGB: combGB,
                                        keep: prevKeep + nextKeep, valueHeads: hv,
                                        tapeFormat: .kDeltaFP32))
                            } else {
                                // Overflow branch: fold the new window from foldedBase.
                                actual.append(
                                    fold(
                                        base: foldedBase, tape: gotStep.tape,
                                        tapeGB: gotStep.tapeGB, keep: nextKeep,
                                        valueHeads: hv, tapeFormat: .kDeltaFP32))
                            }
                        }
                        try error.check()
                        guard bitEqual(expected, actual) else { return false }
                        if s == 4, prevKeep == 2, !usePacked {
                            try checkedEval(foldedBase, refStep.stateFinal)
                            timedInputs = (qkv2, z2, a2, b2, conv2, [basePrev, foldedBase, refStep.stateFinal])
                        }
                    }
                }
            }

            // 3. Self-qualify on 24 balanced pairs: require replay speedup AND
            //    veto if full-accept verify producer regresses (> 1.005x).
            guard let timed = timedInputs else { return false }
            let usePackedReplay = packed[4]?.contains(2) ?? false
            let usePackedStep = packed[4]?.contains(0) ?? false
            let replayWins = try Qwen4ExpKernelChoice.preferAlternative(
                "GDN delta tape replay width=4 keep=2", outputs: 5,
                trials: 24, cutoff: 0.985
            ) { useDelta, i in
                let prev = useDelta ? prevDelta : prevQKV
                let res = stepWithPrevReplay(
                    qkv: timed.qkv, z: timed.z, a: timed.a, b: timed.b,
                    convState: timed.conv, convWeight: gdn.conv1d.weight,
                    baseSSM: timed.states[i], prevTape: prev.tape, prevTapeGB: prev.tapeGB,
                    prevKeep: 2, aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: scale,
                    normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: hk,
                    valueHeads: hv, vec: true, packed: usePackedReplay, deltaTape: useDelta)
                try error.check()
                return res?.outputs ?? []
            }
            guard replayWins else {
                FileHandle.standardError.write(
                    Data("[qwen4-gdn-delta-tape] bitcheck=ok replay=kept-original\n".utf8))
                return false
            }
            let producerRatio = try Qwen4ExpKernelChoice.upperMedianRatio(
                outputs: 5, trials: 24
            ) { useDelta, i in
                let res = step(
                    qkv: timed.qkv, z: timed.z, a: timed.a, b: timed.b,
                    convState: timed.conv, convWeight: gdn.conv1d.weight,
                    ssm: timed.states[i], aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: scale,
                    normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: hk,
                    valueHeads: hv, vec: true, packed: usePackedStep, deltaTape: useDelta)
                try error.check()
                return res?.outputs ?? []
            }
            let accepted = (producerRatio ?? 2.0) <= 1.005
            let ratioStr = producerRatio.map { String(format: "%.4f", $0) } ?? "err"
            FileHandle.standardError.write(
                Data(
                    ("[qwen4-gdn-delta-tape] bitcheck=ok producerRatio=\(ratioStr) "
                        + (accepted ? "selected\n" : "vetoed\n")).utf8))
            return accepted
        }) ?? false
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
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-gdn-deferred] load-time self-check: \(result.checked) probes, "
            + "\(result.checked - result.failed) ok, \(result.failed) mismatched "
            + "replay=\(Qwen4ExpGDNDeferred.fusedReplayVerified), "
            + "packed=\(Qwen4ExpGDNDeferred.packedCount), "
            + "deltaTape=\(Qwen4ExpGDNDeferred.deltaTapeVerified), "
            + "(any ordinary mismatch keeps the stacked path), active=\(Qwen4ExpGDNDeferred.verified), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}

extension Qwen35GatedDeltaNet {
    /// The MTP verify window of one row with the deferred state stack: the
    /// stacked verify launch's values (`cbv2ForwardCaptured`'s fused branch),
    /// staged as a compact prefix replay. nil (nothing staged) where the mode
    /// is not active or the layer is not covered.
    func qwen4DeferredVerify(
        _ inputs: MLXArray, modelLayerIndex: Int,
        recurrentState: [CBv2RecurrentStateEvaluation]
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
        let (qkv, z, b, a) = projectInputs(projectionInput, B: B, S: S)
        let state = recurrentState[0].inputState(modelLayerIndex: modelLayerIndex)
        let convState =
            state?.conv
            ?? MLXArray.zeros([1, convKernelSize - 1, convDim], dtype: inputs.dtype)
        let ssmState =
            state?.ssm ?? MLXArray.zeros([1, numVHeads, headVDim, headKDim], dtype: .float32)
        let qScale = Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k
        let vec = Qwen4ExpGDNVecState.scope
        let options = vec
            ? Qwen4ExpGDNDeferred.options(
                hk: numKHeads, hv: numVHeads, channels: convDim, steps: S)
            : (replay: false, packed: Set<Int>(), deltaTape: false)
        let useFusedReplay = options.replay
        let candidate = useFusedReplay ? state?.pendingReplay : nil
        let useDeltaTape =
            options.deltaTape && (candidate == nil || candidate?.tapeFormat == .kDeltaFP32)
        var fused: Qwen4ExpGDNDeferred.Step?
        if let pending = candidate {
            let replayDelta = pending.tapeFormat == .kDeltaFP32
            func replay(_ packed: Bool) -> Qwen4ExpGDNDeferred.Step? {
                Qwen4ExpGDNDeferred.stepWithPrevReplay(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, baseSSM: pending.base,
                    prevTape: pending.tape, prevTapeGB: pending.tapeGB, prevKeep: pending.keep,
                    aLog: aLog, dtBias: dtBias, qScale: qScale,
                    normWeight: norm.weight, eps: norm.eps, keyHeads: numKHeads,
                    valueHeads: numVHeads, vec: vec, packed: packed, deltaTape: replayDelta)
            }
            if options.packed.contains(pending.keep) { fused = replay(true) }
            if fused == nil { fused = replay(false) }
        }
        // A replay guard miss must use the committed lazy fold for both step and commit.
        let pending = fused == nil ? nil : candidate
        if fused == nil {
            func ordinary(_ packed: Bool) -> Qwen4ExpGDNDeferred.Step? {
                Qwen4ExpGDNDeferred.step(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, ssm: ssmState, aLog: aLog, dtBias: dtBias,
                    qScale: qScale, normWeight: norm.weight, eps: norm.eps,
                    keyHeads: numKHeads, valueHeads: numVHeads, vec: vec, packed: packed,
                    deltaTape: useDeltaTape)
            }
            if options.packed.contains(0) { fused = ordinary(true) }
            if fused == nil { fused = ordinary(false) }
        }
        guard let fused else { return nil }
        let convStack = fused.convStack.reshaped(S, convKernelSize - 1, convDim)
        let tape = fused.tape
        let tapeGB = fused.tapeGB
        let tapeFormat = fused.tapeFormat
        let carried = pending != nil && tape.dim(1) > S
        let valueHeads = numVHeads
        let kept = [convStack, tape, tapeGB]
        let materialized = ([convStack, fused.stateFinal, tape, tapeGB]).reduce(0) {
            $0 + $1.nbytes
        }
        let strictRoots: [MLXArray] =
            if let pending {
                kept + [pending.base, pending.tape, pending.tapeGB, ssmState]
            } else {
                kept + [ssmState]
            }
        // A prepended prefix is already charged in the materialized tape.
        let prefixBytes = pending.map {
            !carried && $0.keep < Qwen4ExpGDNDeferred.maxFusedReplayKeep
                ? ($0.keep + S) * (tape.nbytes + tapeGB.nbytes) / S : 0
        } ?? 0
        let strictBytes = strictRoots.reduce(prefixBytes) { $0 + $1.nbytes }
        do {
            try recurrentState[0].stagePrefixReplay(
                modelLayerIndex: modelLayerIndex, positions: S,
                finalConv: convStack[(S - 1) ..< S], finalSSM: fused.stateFinal,
                materializedByteCount: materialized, evaluationRoots: kept,
                strictReplayRetainedByteCount: strictBytes,
                strictReplayRetainedRoots: strictRoots,
                fullAcceptanceRetainedByteCount: convStack.nbytes,
                fullAcceptanceRetainedRoots: [convStack],
                replay: { keep in
                    var nextReplay: CBv2RecurrentLayerState.PendingReplay?
                    let nextSSM: MLXArray
                    if useFusedReplay, let pending,
                        pending.tapeFormat == tapeFormat,
                        pending.keep + keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep
                    {
                        let combinedTape = carried ? tape : contiguous(
                            concatenated([pending.tape[0..., 0 ..< pending.keep], tape], axis: 1))
                        let combinedGB = carried ? tapeGB : contiguous(
                            concatenated([pending.tapeGB[0..., 0 ..< pending.keep], tapeGB], axis: 1))
                        let totalKeep = pending.keep + keep
                        nextSSM = Qwen4ExpGDNDeferred.fold(
                            base: pending.base, tape: combinedTape, tapeGB: combinedGB,
                            keep: totalKeep, valueHeads: valueHeads, tapeFormat: tapeFormat)
                        nextReplay = .init(
                            base: pending.base, tape: combinedTape, tapeGB: combinedGB,
                            keep: totalKeep, tapeFormat: tapeFormat)
                    } else {
                        nextSSM = Qwen4ExpGDNDeferred.fold(
                            base: ssmState, tape: tape, tapeGB: tapeGB, keep: keep,
                            valueHeads: valueHeads, tapeFormat: tapeFormat)
                        if useFusedReplay, keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep {
                            nextReplay = .init(
                                base: ssmState, tape: tape, tapeGB: tapeGB, keep: keep,
                                tapeFormat: tapeFormat)
                        }
                    }
                    return CBv2RecurrentLayerState(
                        conv: convStack[(keep - 1) ..< keep],
                        ssm: nextSSM, pendingReplay: nextReplay)
                })
        } catch {
            preconditionFailure(
                "Qwen4 deferred GDN replay stage failed at layer \(modelLayerIndex): \(error)")
        }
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
        return Qwen4ExpAffineQMM.apply(outProj, projectionOutInput, tile: qwen4Tile ? true : nil)
    }
}
