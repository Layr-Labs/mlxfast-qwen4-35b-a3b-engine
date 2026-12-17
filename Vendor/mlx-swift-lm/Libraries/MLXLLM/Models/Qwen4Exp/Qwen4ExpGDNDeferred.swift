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
// and any mismatch keeps the stacked path.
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
    nonisolated(unsafe) private static var verifiedFlag = false
    private struct ReplayKey: Equatable {
        let hk: Int
        let hv: Int
        let channels: Int
        let rps: Int
    }

    // Fold configuration is immutable process-wide. Publish both verdicts together.
    nonisolated(unsafe) private static var replayKey: ReplayKey?
    static var verified: Bool { lock.withLock { verifiedFlag } }
    static var fusedReplayVerified: Bool { lock.withLock { replayKey != nil } }

    fileprivate static func canReplay(hk: Int, hv: Int, channels: Int, steps: Int) -> Bool {
        let key = ReplayKey(hk: hk, hv: hv, channels: channels,
            rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup)
        return (2 ... 8).contains(steps) && lock.withLock { replayKey == key }
    }

    /// Kill: `DARKBLOOM_QWEN4_GDN_FUSED_REPLAY=0`.
    static let fusedReplayEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_FUSED_REPLAY"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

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
        /// [1, S, 3, HV, 128] bf16: q (scaled), k, v after conv/SiLU/L2.
        let tape: MLXArray
        /// [1, S, HV, 2] fp32: decay, beta.
        let tapeGB: MLXArray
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

    private static func makeStepKernel(vec: Bool) -> MLXFast.MLXFastKernel? {
        guard let src = deferredSource(vec: vec) else { return nil }
        return MLXFast.metalKernel(
            name: vec ? "qwen4_gdn_window_step_deferred_vec" : "qwen4_gdn_window_step_deferred",
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps",
            ],
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb"],
            source: src, header: Qwen4ExpGDNFusedStep.header, ensureRowContiguous: false)
    }

    private static let stepKernel = makeStepKernel(vec: false)
    private static let stepKernelVec = makeStepKernel(vec: true)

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

    private static let launchCacheLimit = 64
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
            if stepLaunchCache.count < launchCacheLimit {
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
            if foldLaunchCache.count < launchCacheLimit {
                foldLaunchCache[key] = launch
            }
            return launch
        }
    }

    static func deferredReplaySource(vec: Bool) -> String? {
        guard var out = deferredSource(vec: vec) else { return nil }
        let anchor = "for (int s = 0; s < S; ++s) {"
        guard out.components(separatedBy: anchor).count == 2 else { return nil }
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
                const uint dv_idx = sg + NSG * uint(r);
                auto delta = (v_[dv_idx] - kv_mem[r]) * beta_v;
                for (int i = 0; i < n_per_t; ++i) {
                  state[r][i] = state[r][i] + k_reg[i] * delta;
                }
              }
            }
            """
        out = out.replacingOccurrences(of: anchor, with: replayLoop + "\n" + anchor)
        return out
    }

    private static func makeStepReplayKernel(vec: Bool) -> MLXFast.MLXFastKernel? {
        guard let src = deferredReplaySource(vec: vec) else { return nil }
        return MLXFast.metalKernel(
            name: vec
                ? "qwen4_gdn_window_step_deferred_replay_vec"
                : "qwen4_gdn_window_step_deferred_replay",
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps", "prev_tape", "prev_gb",
            ],
            outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb"],
            source: src, header: Qwen4ExpGDNFusedStep.header, ensureRowContiguous: false)
    }

    private static let stepReplayKernel = makeStepReplayKernel(vec: false)
    private static let stepReplayKernelVec = makeStepReplayKernel(vec: true)

    /// B == 1 verify window fusing a previous partial-acceptance prefix replay
    /// directly in registers before stepping the new window; nil where not covered.
    static func stepWithPrevReplay(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, baseSSM: MLXArray,
        prevTape: MLXArray, prevTapeGB: MLXArray, prevKeep: Int,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int, vec: Bool
    ) -> Step? {
        guard let kernel = vec ? stepReplayKernelVec : stepReplayKernel,
            prevKeep >= 1, prevKeep <= maxFusedReplayKeep,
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
            kernel.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads),
                    ("C", channels), ("S", steps), ("RPS", rps),
                    ("PREV_KEEP", prevKeep),
                ],
                grid: (32, 128 / rps, valueHeads),
                threadGroup: (32, 128 / rps, 1),
                outputShapes: [
                    [1, steps, valueHeads, 128], [1, steps, 3, channels],
                    [1, valueHeads, 128, 128], [1, steps, 3, valueHeads, 128],
                    [1, steps, valueHeads, 2],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32])
        }
        let o = launch([
            qkv, z, a, b, convState, convWeight, baseSSM, aLog, dtBias, qScale.reshaped([1]),
            normWeight, epsilon, contiguous(prevTape), contiguous(prevTapeGB),
        ])
        return Step(
            normed: o[0], convStack: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4])
    }

    /// B == 1 verify window with the deferred state; nil where not covered.
    static func step(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, ssm: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int, vec: Bool
    ) -> Step? {
        guard let kernel = vec ? stepKernelVec : stepKernel,
            qkv.ndim == 3, qkv.dim(0) == 1, convState.ndim == 3,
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
                grid: (32, 128 / rps, valueHeads),
                threadGroup: (32, 128 / rps, 1),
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

    private static func bitEqual(_ x: MLXArray, _ y: MLXArray) -> Bool {
        guard x.shape == y.shape, x.dtype == y.dtype else { return false }
        let size = x.dtype.size
        let word: DType = size == 4 ? .uint32 : .uint16
        return arrayEqual(x.view(dtype: word), y.view(dtype: word)).item(Bool.self)
    }

    /// Compares, on this model's own GDN parameters and random inputs, the
    /// stacked launch against the deferred launch + fold: outputs, conv stack,
    /// the last state and the fold for every keep, S = 2...8, both state-load
    /// kernels. Sets `verified`.
    static func selfCheck(_ gdn: Qwen35GatedDeltaNet) -> (checked: Int, failed: Int) {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            gdn.qkNormalization == .qwen4L2, gdn.conv1d.bias == nil
        else {
            lock.withLock {
                verifiedFlag = false
                replayKey = nil
            }
            return (0, 0)
        }
        let hv = gdn.numVHeads
        let hk = gdn.numKHeads
        let channels = gdn.convDim
        let scale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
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
                eval(
                    [reference.normed, reference.convStack, reference.stateStack,
                        deferred.normed, deferred.convStack, deferred.stateFinal]
                        + folds)
                var ok =
                    bitEqual(reference.normed, deferred.normed)
                    && bitEqual(reference.convStack, deferred.convStack)
                    && bitEqual(
                        reference.stateStack[0..., (s - 1) ..< s].reshaped(1, hv, 128, 128),
                        deferred.stateFinal)
                for keep in 1 ..< s {
                    ok =
                        ok
                        && bitEqual(
                            reference.stateStack[0..., (keep - 1) ..< keep]
                                .reshaped(1, hv, 128, 128),
                            folds[keep - 1])
                }
                if !ok { failed += 1 }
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
                        eval(
                            refStep.normed, refStep.convStack, refStep.stateFinal,
                            fusedStep.normed, fusedStep.convStack, fusedStep.stateFinal,
                            refStep.tape, fusedStep.tape, refStep.tapeGB, fusedStep.tapeGB)
                        if !(bitEqual(refStep.normed, fusedStep.normed)
                            && bitEqual(refStep.convStack, fusedStep.convStack)
                            && bitEqual(refStep.stateFinal, fusedStep.stateFinal)
                            && bitEqual(refStep.tape, fusedStep.tape)
                            && bitEqual(refStep.tapeGB, fusedStep.tapeGB))
                        {
                            replayOK = false
                            break
                        }
                    }
                    if !replayOK { break }
                }
            } else {
                replayOK = false
            }
        }
        let key = ReplayKey(hk: hk, hv: hv, channels: channels,
            rps: Qwen4ExpGDNFusedStep.rowsPerSimdgroup)
        lock.withLock {
            verifiedFlag = ordinaryOK
            replayKey = replayOK ? key : nil
        }
        return (checked, failed)
    }
}

extension Qwen4ExpTextModel {
    /// The deferred GDN state's load-time self-check (one GDN layer's
    /// parameters cover every layer's shapes).
    func prepareGDNDeferredSelfCheck() {
        guard Qwen4ExpGDNDeferred.enabledByEnvironment,
            let gdn = model.layers.first(where: { $0.linearAttn != nil })?.linearAttn
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let result = Qwen4ExpGDNDeferred.selfCheck(gdn)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-gdn-deferred] load-time self-check: \(result.checked) probes, "
            + "\(result.checked - result.failed) ok, \(result.failed) mismatched "
            + "replay=\(Qwen4ExpGDNDeferred.fusedReplayVerified), "
            + "(any ordinary mismatch keeps the stacked path), active=\(Qwen4ExpGDNDeferred.verified), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    /// Qualify compiled pure target GDN verification traces (`W = 2, 3, 4`)
    /// bitwise and by alternating timing (`Qwen4ExpKernelChoice`), installing
    /// per-layer traces only for widths that pass both checks.
    func prepareGDNVerifyTrace() {
        guard Qwen4ExpGDNVerifyTrace.enabledInProcess,
            Qwen4ExpGDNDeferred.verified,
            Qwen4ExpGDNStackedVerify.isEnabled(),
            Qwen4ExpGDNFusedStep.isVerifyEnabled,
            Qwen4ExpFusions.isEnabled
        else { return }
        let gdnLayers = model.layers.filter { $0.isLinear && $0.linearAttn != nil }
        guard let sampleLayer = gdnLayers.first, let sampleGDN = sampleLayer.linearAttn else {
            return
        }
        let start = DispatchTime.now().uptimeNanoseconds
        var selectedWidths: [Int] = []
        for width in [2, 3, 4] {
            let qualified = Qwen4ExpGDNVecState.$scope.withValue(sampleLayer.vecGDNState) {
                Qwen4ExpGDNVerifyTrace.qualify(
                    sampleGDN, width: width, vec: sampleLayer.vecGDNState)
            }
            guard qualified else { continue }
            var allCompiled = true
            var built: [(Qwen4ExpDecoderLayer, Qwen4ExpGDNVerifyTrace.CompiledTrace)] = []
            built.reserveCapacity(gdnLayers.count)
            for layer in gdnLayers {
                guard let gdn = layer.linearAttn,
                    let trace = Qwen4ExpGDNVerifyTrace.makeTrace(
                        gdn, width: width, vec: layer.vecGDNState)
                else {
                    allCompiled = false
                    break
                }
                built.append((layer, trace))
            }
            if allCompiled {
                for (layer, trace) in built {
                    layer.gdnVerifyTracePlan.install(trace)
                }
                selectedWidths.append(width)
            }
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let message =
            "[qwen4-gdn-verify-trace] load-time qualification: selected=\(selectedWidths), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}

/// Model-owned compiled pure target GDN verification graphs for `W = 2, 3, 4`
/// (`pending == nil`), eliminating repeated Swift projection/slice/step/outProj
/// graph construction across all 30 linear-attention layers per verify round.
/// Kill switch: `DARKBLOOM_QWEN4_GDN_VERIFY_TRACE=0`.
enum Qwen4ExpGDNVerifyTrace {
    static let envFlag = "DARKBLOOM_QWEN4_GDN_VERIFY_TRACE"

    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// Test-only override to skip timing qualification while still enforcing
    /// bitwise verification.
    @TaskLocal static var skipTimingForTesting = false

    struct Signature: Equatable, @unchecked Sendable {
        let qkvId: ObjectIdentifier
        let zId: ObjectIdentifier
        let bId: ObjectIdentifier
        let aId: ObjectIdentifier
        let outId: ObjectIdentifier
        let qkvW: UnsafeMutableRawPointer?
        let qkvS: UnsafeMutableRawPointer?
        let qkvB: UnsafeMutableRawPointer?
        let zW: UnsafeMutableRawPointer?
        let zS: UnsafeMutableRawPointer?
        let zB: UnsafeMutableRawPointer?
        let bW: UnsafeMutableRawPointer?
        let bS: UnsafeMutableRawPointer?
        let bB: UnsafeMutableRawPointer?
        let aW: UnsafeMutableRawPointer?
        let aS: UnsafeMutableRawPointer?
        let aB: UnsafeMutableRawPointer?
        let outW: UnsafeMutableRawPointer?
        let outS: UnsafeMutableRawPointer?
        let outB: UnsafeMutableRawPointer?
        let convW: UnsafeMutableRawPointer?
        let aLog: UnsafeMutableRawPointer?
        let dtBias: UnsafeMutableRawPointer?
        let normW: UnsafeMutableRawPointer?
        let normEps: UInt32
        let vec: Bool
        let qwen4Tile: Bool
        let qwen4NarrowTile: Bool
        let hiddenSize: Int

        static func capture(_ gdn: Qwen35GatedDeltaNet, vec: Bool) -> Signature? {
            guard let qkv = gdn.inProjQKV as? QuantizedLinear,
                let z = gdn.inProjZ as? QuantizedLinear,
                let b = gdn.inProjB as? QuantizedLinear,
                let a = gdn.inProjA as? QuantizedLinear,
                let out = gdn.outProj as? QuantizedLinear
            else { return nil }
            return Signature(
                qkvId: ObjectIdentifier(qkv), zId: ObjectIdentifier(z),
                bId: ObjectIdentifier(b), aId: ObjectIdentifier(a),
                outId: ObjectIdentifier(out),
                qkvW: qkv.weight.ctx.ctx, qkvS: qkv.scales.ctx.ctx, qkvB: qkv.biases?.ctx.ctx,
                zW: z.weight.ctx.ctx, zS: z.scales.ctx.ctx, zB: z.biases?.ctx.ctx,
                bW: b.weight.ctx.ctx, bS: b.scales.ctx.ctx, bB: b.biases?.ctx.ctx,
                aW: a.weight.ctx.ctx, aS: a.scales.ctx.ctx, aB: a.biases?.ctx.ctx,
                outW: out.weight.ctx.ctx, outS: out.scales.ctx.ctx, outB: out.biases?.ctx.ctx,
                convW: gdn.conv1d.weight.ctx.ctx,
                aLog: gdn.aLog.ctx.ctx,
                dtBias: gdn.dtBias.ctx.ctx,
                normW: gdn.norm.weight.ctx.ctx,
                normEps: gdn.norm.eps.bitPattern,
                vec: vec,
                qwen4Tile: gdn.qwen4Tile,
                qwen4NarrowTile: gdn.qwen4NarrowTile,
                hiddenSize: out.weight.dim(0))
        }
    }

    final class CompiledTrace: @unchecked Sendable {
        let width: Int
        let signature: Signature
        let call: ([MLXArray]) -> [MLXArray]

        init(
            width: Int, signature: Signature,
            call: @escaping ([MLXArray]) -> [MLXArray]
        ) {
            self.width = width
            self.signature = signature
            self.call = call
        }

        func matches(
            _ gdn: Qwen35GatedDeltaNet, inputs: MLXArray, convState: MLXArray,
            ssmState: MLXArray, vec: Bool
        ) -> Bool {
            guard inputs.dtype == .bfloat16, inputs.ndim == 3,
                inputs.dim(0) == 1, inputs.dim(1) == width,
                inputs.dim(2) == signature.hiddenSize,
                convState.dtype == .bfloat16, convState.ndim == 3,
                convState.dim(0) == 1, convState.dim(1) == gdn.convKernelSize - 1,
                convState.dim(2) == gdn.convDim,
                ssmState.dtype == .float32, ssmState.ndim == 4,
                ssmState.dim(0) == 1, ssmState.dim(1) == gdn.numVHeads,
                ssmState.dim(2) == gdn.headVDim, ssmState.dim(3) == gdn.headKDim,
                Signature.capture(gdn, vec: vec) == signature
            else { return false }
            return true
        }
    }

    /// Plain Swift cache box (invisible to `Module` parameter reflection)
    /// owned by each `Qwen4ExpDecoderLayer`.
    final class Plan: @unchecked Sendable {
        private var w2: CompiledTrace?
        private var w3: CompiledTrace?
        private var w4: CompiledTrace?

        func install(_ trace: CompiledTrace) {
            switch trace.width {
            case 2: w2 = trace
            case 3: w3 = trace
            case 4: w4 = trace
            default: break
            }
        }

        func clear() {
            w2 = nil
            w3 = nil
            w4 = nil
        }

        func trace(forWidth width: Int) -> CompiledTrace? {
            switch width {
            case 2: return w2
            case 3: return w3
            case 4: return w4
            default: return nil
            }
        }
    }

    static func uncompiledStep(
        _ gdn: Qwen35GatedDeltaNet, inputs: MLXArray, convState: MLXArray,
        ssmState: MLXArray, width: Int, vec: Bool
    ) -> [MLXArray]? {
        let (qkv, z, b, a) = gdn.projectInputs(inputs, B: 1, S: width)
        let qScale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        guard let fused = Qwen4ExpGDNDeferred.step(
            qkv: qkv, z: z, a: a, b: b, convState: convState,
            convWeight: gdn.conv1d.weight, ssm: ssmState, aLog: gdn.aLog, dtBias: gdn.dtBias,
            qScale: qScale, normWeight: gdn.norm.weight, eps: gdn.norm.eps,
            keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads, vec: vec)
        else { return nil }
        let convStack = fused.convStack.reshaped(width, gdn.convKernelSize - 1, gdn.convDim)
        let projectionOutInput = Qwen4ExpWeightWarm.before(
            fused.normed.reshaped(1, width, -1), .recurrentOut,
            weights: [gdn.outProj.weight], anchor: qkv)
        let branch: MLXArray
        if gdn.qwen4NarrowTile,
            let narrow = Qwen4ExpNarrowProjection.apply(
                gdn.outProj, projectionOutInput, role: .outProjection)
        {
            branch = narrow
        } else {
            branch = Qwen4ExpAffineQMM.apply(
                gdn.outProj, projectionOutInput, tile: gdn.qwen4Tile ? true : nil)
        }
        return [branch, convStack, fused.stateFinal, fused.tape, fused.tapeGB]
    }

    static func makeTrace(
        _ gdn: Qwen35GatedDeltaNet, width: Int, vec: Bool
    ) -> CompiledTrace? {
        guard (2 ... 4).contains(width),
            gdn.qkNormalization == .qwen4L2,
            case .sigmoid = gdn.norm.gateActivation,
            gdn.conv1d.bias == nil,
            !(gdn.inProjQKV is HadamardQuantizedLinear),
            gdn.prepareFusedInputProjection(),
            let signature = Signature.capture(gdn, vec: vec)
        else { return nil }
        let qScale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        let compiled = compile(inputs: [], outputs: []) {
            [unowned gdn, width, vec, qScale] (args: [MLXArray]) -> [MLXArray] in
            let x = args[0]
            let convState = args[1]
            let ssmState = args[2]
            let (qkv, z, b, a) = gdn.projectInputs(x, B: 1, S: width)
            guard let fused = Qwen4ExpGDNDeferred.step(
                qkv: qkv, z: z, a: a, b: b, convState: convState,
                convWeight: gdn.conv1d.weight, ssm: ssmState, aLog: gdn.aLog,
                dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight,
                eps: gdn.norm.eps, keyHeads: gdn.numKHeads, valueHeads: gdn.numVHeads,
                vec: vec)
            else {
                preconditionFailure("Compiled GDN verify trace invoked on unsupported step")
            }
            let convStack = fused.convStack.reshaped(width, gdn.convKernelSize - 1, gdn.convDim)
            let projectionOutInput = Qwen4ExpWeightWarm.before(
                fused.normed.reshaped(1, width, -1), .recurrentOut,
                weights: [gdn.outProj.weight], anchor: qkv)
            let branch: MLXArray
            if gdn.qwen4NarrowTile,
                let narrow = Qwen4ExpNarrowProjection.apply(
                    gdn.outProj, projectionOutInput, role: .outProjection)
            {
                branch = narrow
            } else {
                branch = Qwen4ExpAffineQMM.apply(
                    gdn.outProj, projectionOutInput, tile: gdn.qwen4Tile ? true : nil)
            }
            return [branch, convStack, fused.stateFinal, fused.tape, fused.tapeGB]
        }
        return CompiledTrace(width: width, signature: signature, call: compiled)
    }

    private static func bitwiseEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
        guard a.shape == b.shape, a.dtype == b.dtype else { return false }
        switch a.dtype {
        case .bfloat16, .float16:
            return arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16)).item(Bool.self)
        case .float32:
            return arrayEqual(a.view(dtype: .uint32), b.view(dtype: .uint32)).item(Bool.self)
        default:
            return arrayEqual(a, b).item(Bool.self)
        }
    }

    /// Bitwise verification of all 5 outputs and every accepted-prefix fold,
    /// followed by alternating timing qualification via `Qwen4ExpKernelChoice`.
    static func qualify(
        _ gdn: Qwen35GatedDeltaNet, width: Int, vec: Bool
    ) -> Bool {
        guard let trace = makeTrace(gdn, width: width, vec: vec) else { return false }
        let hidden = trace.signature.hiddenSize
        var lastX: MLXArray!
        var lastConv: MLXArray!
        var lastSSM: MLXArray!
        for seed in 0 ..< 2 {
            let k1 = MLXRandom.key(UInt64(51_000 + width * 97 + seed * 13))
            let k2 = MLXRandom.key(UInt64(52_000 + width * 97 + seed * 13))
            let k3 = MLXRandom.key(UInt64(53_000 + width * 97 + seed * 13))
            let x = (MLXRandom.normal([1, width, hidden], key: k1) * 0.4).asType(.bfloat16)
            let conv = (MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim], key: k2) * 0.3)
                .asType(.bfloat16)
            let ssm = (MLXRandom.normal(
                [1, gdn.numVHeads, gdn.headVDim, gdn.headKDim], key: k3) * 0.2).asType(.float32)
            eval(x, conv, ssm)
            guard let ref = uncompiledStep(
                gdn, inputs: x, convState: conv, ssmState: ssm, width: width, vec: vec)
            else { return false }
            let cand = trace.call([x, conv, ssm])
            guard ref.count == 5, cand.count == 5 else { return false }
            eval(ref + cand)
            for idx in 0 ..< 5 {
                if !bitwiseEqual(ref[idx], cand[idx]) { return false }
            }
            for keep in 1 ..< width {
                let refFold = Qwen4ExpGDNDeferred.fold(
                    base: ssm, tape: ref[3], tapeGB: ref[4], keep: keep,
                    valueHeads: gdn.numVHeads)
                let candFold = Qwen4ExpGDNDeferred.fold(
                    base: ssm, tape: cand[3], tapeGB: cand[4], keep: keep,
                    valueHeads: gdn.numVHeads)
                eval(refFold, candFold)
                if !bitwiseEqual(refFold, candFold) { return false }
            }
            lastX = x
            lastConv = conv
            lastSSM = ssm
        }
        if skipTimingForTesting { return true }
        // Warm both paths before alternating timing comparison.
        for _ in 0 ..< 2 {
            if let r = uncompiledStep(
                gdn, inputs: lastX, convState: lastConv, ssmState: lastSSM, width: width, vec: vec)
            {
                eval(r)
            }
            eval(trace.call([lastX, lastConv, lastSSM]))
        }
        // Dependent 4-step chain per iteration (12 GDN steps per sample) to
        // reflect real multi-layer decode host build + GPU evaluation.
        let chosen = (try? Qwen4ExpKernelChoice.preferAlternative(
            "qwen4-shot8-gdn-W\(width)", outputs: 5) { useTrace, _ in
            var curX = lastX!
            var curConv = lastConv!
            var curSSM = lastSSM!
            var out: [MLXArray] = []
            for _ in 0 ..< 4 {
                if useTrace {
                    out = trace.call([curX, curConv, curSSM])
                } else if let r = uncompiledStep(
                    gdn, inputs: curX, convState: curConv, ssmState: curSSM, width: width, vec: vec)
                {
                    out = r
                } else {
                    return []
                }
                curX = out[0]
                curConv = out[1][(width - 1) ..< width]
                curSSM = out[2]
            }
            return out
        }) ?? false
        return chosen
    }
}

extension Qwen35GatedDeltaNet {
    /// The MTP verify window of one row with the deferred state stack: the
    /// stacked verify launch's values (`cbv2ForwardCaptured`'s fused branch),
    /// staged as a compact prefix replay. nil (nothing staged) where the mode
    /// is not active or the layer is not covered.
    func qwen4DeferredVerify(
        _ inputs: MLXArray, modelLayerIndex: Int,
        recurrentState: [CBv2RecurrentStateEvaluation],
        verifyTracePlan: Qwen4ExpGDNVerifyTrace.Plan? = nil
    ) -> MLXArray? {
        let B = inputs.dim(0)
        let S = inputs.dim(1)
        guard B == 1, recurrentState.count == 1, Qwen4ExpGDNDeferred.active(positions: S),
            qkNormalization == .qwen4L2, Qwen4ExpGDNStackedVerify.isEnabled(),
            Qwen4ExpGDNFusedStep.isVerifyEnabled, Qwen4ExpFusions.isEnabled,
            case .sigmoid = norm.gateActivation, conv1d.bias == nil,
            !(inProjQKV is HadamardQuantizedLinear)
        else { return nil }
        let state = recurrentState[0].inputState(modelLayerIndex: modelLayerIndex)
        let convState =
            state?.conv
            ?? MLXArray.zeros([1, convKernelSize - 1, convDim], dtype: inputs.dtype)
        let ssmState =
            state?.ssm ?? MLXArray.zeros([1, numVHeads, headVDim, headKDim], dtype: .float32)
        let vec = Qwen4ExpGDNVecState.scope
        let useFusedReplay = vec && Qwen4ExpGDNDeferred.canReplay(
            hk: numKHeads, hv: numVHeads, channels: convDim, steps: S)
        let candidate = useFusedReplay ? state?.pendingReplay : nil

        let pending: CBv2RecurrentLayerState.PendingReplay?
        let convStack: MLXArray
        let stateFinal: MLXArray
        let tape: MLXArray
        let tapeGB: MLXArray
        let tracedBranch: MLXArray?
        let normedOutput: MLXArray?
        let warmAnchor: MLXArray?

        if candidate == nil,
            Qwen4ExpGDNVerifyTrace.enabledInProcess,
            Qwen4ExpStageRepeat.spec == nil,
            let trace = verifyTracePlan?.trace(forWidth: S),
            trace.matches(self, inputs: inputs, convState: convState, ssmState: ssmState, vec: vec)
        {
            let out = trace.call([inputs, convState, ssmState])
            pending = nil
            tracedBranch = out[0]
            convStack = out[1]
            stateFinal = out[2]
            tape = out[3]
            tapeGB = out[4]
            normedOutput = nil
            warmAnchor = nil
        } else {
            let projectionInput = Qwen4ExpStageRepeat.chained("gdn.vin", inputs) {
                self.projectInputs($0, B: B, S: S).qkv
            }
            let (qkv, z, b, a) = projectInputs(projectionInput, B: B, S: S)
            let qScale = Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k
            var fused: Qwen4ExpGDNDeferred.Step?
            if let cand = candidate {
                fused = Qwen4ExpGDNDeferred.stepWithPrevReplay(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, baseSSM: cand.base,
                    prevTape: cand.tape, prevTapeGB: cand.tapeGB, prevKeep: cand.keep,
                    aLog: aLog, dtBias: dtBias, qScale: qScale,
                    normWeight: norm.weight, eps: norm.eps, keyHeads: numKHeads,
                    valueHeads: numVHeads, vec: vec)
            }
            // A replay guard miss must use the committed lazy fold for both step and commit.
            pending = fused == nil ? nil : candidate
            if fused == nil {
                fused = Qwen4ExpGDNDeferred.step(
                    qkv: qkv, z: z, a: a, b: b, convState: convState,
                    convWeight: conv1d.weight, ssm: ssmState, aLog: aLog, dtBias: dtBias,
                    qScale: qScale, normWeight: norm.weight, eps: norm.eps,
                    keyHeads: numKHeads, valueHeads: numVHeads, vec: vec)
            }
            guard let fused else { return nil }
            convStack = fused.convStack.reshaped(S, convKernelSize - 1, convDim)
            stateFinal = fused.stateFinal
            tape = fused.tape
            tapeGB = fused.tapeGB
            tracedBranch = nil
            normedOutput = fused.normed
            warmAnchor = qkv
        }
        let valueHeads = numVHeads
        let kept = [convStack, tape, tapeGB]
        let materialized = ([convStack, stateFinal, tape, tapeGB]).reduce(0) {
            $0 + $1.nbytes
        }
        let strictRoots: [MLXArray] =
            if let pending {
                kept + [pending.base, pending.tape, pending.tapeGB, ssmState]
            } else {
                kept + [ssmState]
            }
        // Charge the additional concatenated buffers on a chained strict commit.
        let prefixBytes = pending.map {
            $0.keep < Qwen4ExpGDNDeferred.maxFusedReplayKeep
                ? ($0.keep + S) * (tape.nbytes + tapeGB.nbytes) / S : 0
        } ?? 0
        let strictBytes = strictRoots.reduce(prefixBytes) { $0 + $1.nbytes }
        do {
            try recurrentState[0].stagePrefixReplay(
                modelLayerIndex: modelLayerIndex, positions: S,
                finalConv: convStack[(S - 1) ..< S], finalSSM: stateFinal,
                materializedByteCount: materialized, evaluationRoots: kept,
                strictReplayRetainedByteCount: strictBytes,
                strictReplayRetainedRoots: strictRoots,
                fullAcceptanceRetainedByteCount: convStack.nbytes,
                fullAcceptanceRetainedRoots: [convStack],
                replay: { keep in
                    var nextReplay: CBv2RecurrentLayerState.PendingReplay?
                    let nextSSM: MLXArray
                    if useFusedReplay, let pending,
                        pending.keep + keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep
                    {
                        let combinedTape = contiguous(
                            concatenated([pending.tape[0..., 0 ..< pending.keep], tape], axis: 1))
                        let combinedGB = contiguous(
                            concatenated([pending.tapeGB[0..., 0 ..< pending.keep], tapeGB], axis: 1))
                        let totalKeep = pending.keep + keep
                        nextSSM = Qwen4ExpGDNDeferred.fold(
                            base: pending.base, tape: combinedTape, tapeGB: combinedGB,
                            keep: totalKeep, valueHeads: valueHeads)
                        nextReplay = .init(
                            base: pending.base, tape: combinedTape, tapeGB: combinedGB, keep: totalKeep)
                    } else {
                        nextSSM = Qwen4ExpGDNDeferred.fold(
                            base: ssmState, tape: tape, tapeGB: tapeGB, keep: keep,
                            valueHeads: valueHeads)
                        if useFusedReplay, keep <= Qwen4ExpGDNDeferred.maxFusedReplayKeep {
                            nextReplay = .init(
                                base: ssmState, tape: tape, tapeGB: tapeGB, keep: keep)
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
        if let tracedBranch { return tracedBranch }
        // `out_proj`'s first weights, read beside the window step.
        let projectionOutInput = Qwen4ExpWeightWarm.before(
            normedOutput!.reshaped(B, S, -1), .recurrentOut, weights: [outProj.weight],
            anchor: warmAnchor!)
        if qwen4NarrowTile,
            let narrow = Qwen4ExpNarrowProjection.apply(
                outProj, projectionOutInput, role: .outProjection)
        {
            return narrow
        }
        return Qwen4ExpAffineQMM.apply(outProj, projectionOutInput, tile: qwen4Tile ? true : nil)
    }
}
