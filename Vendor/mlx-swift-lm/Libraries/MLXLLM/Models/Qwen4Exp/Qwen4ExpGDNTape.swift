// Copyright © 2026 Eigen Labs / Darkbloom.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The deferred DeltaNet verify state (`Qwen4ExpGDNDeferred`) with the kept
/// positions replayed inside the next window's launch.
///
/// The deferred window launch writes the state after its last position, and a
/// strict accepted prefix adds one fold launch per layer (read 2 MiB, write
/// 2 MiB) whose output the next window reads again. Here the window launch
/// writes no state, only a tape: each position's value-row deltas, normalized
/// keys and decay (about 130 KiB a layer at four positions). Every commit,
/// full or strict, keeps a lazy replay of the kept positions from the
/// window's start state (`Record`). The next window finds that record, reads
/// the start state itself, replays the kept positions in registers before
/// its own and writes that state once, as its own start state. A strict
/// prefix then costs what full acceptance costs: no fold launch and no final
/// state write. The replay launch runs only if another path reads a kept
/// state.
///
/// A replay applies the window's own state operations in their order
/// (`state * g`, then `state + k * delta` with the delta the window
/// computed), so outputs and kept states keep their bits. A load-time
/// self-check compares the launches with the stacked window launch on the
/// device; any difference keeps the deferred fold.
/// `DARKBLOOM_QWEN4_GDN_TAPE=0` keeps the fold.
enum Qwen4ExpGDNTape {
    static let flag = "DARKBLOOM_QWEN4_GDN_TAPE"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[flag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// FP32 values a (position, value head) of the tape: the 128 value rows'
    /// deltas, the 128 normalized keys, the decay, then padding.
    static let width = 2 * 128 + 4

    /// The window widths the load-time self-check runs. Other widths keep
    /// the deferred fold.
    static let checkedPositions = 2 ... 4

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified = false
    nonisolated(unsafe) private static var records: [ObjectIdentifier: Record] = [:]

    /// On once the load-time self-check passed.
    static var isEnabled: Bool {
        enabledByEnvironment && lock.withLock { verified }
    }

    static func markVerified(_ ok: Bool) {
        lock.withLock { verified = ok }
    }

    /// A kept state built from a tape, and how to build it again.
    final class Record {
        weak var ssm: MLXArray?
        let base: MLXArray
        let tape: MLXArray
        let keep: Int

        init(ssm: MLXArray, base: MLXArray, tape: MLXArray, keep: Int) {
            self.ssm = ssm
            self.base = base
            self.tape = tape
            self.keep = keep
        }
    }

    /// The record of the kept state `ssm` (that array object), or nil.
    static func record(for ssm: MLXArray) -> Record? {
        lock.withLock { () -> Record? in
            guard let record = records[ObjectIdentifier(ssm)], record.ssm === ssm else {
                return nil
            }
            return record
        }
    }

    /// The state after the first `keep` positions of `tape` from `base`: a
    /// lazy replay launch, recorded so the next tape window replays it in
    /// its own launch. Records of released states are dropped here.
    static func keptState(base: MLXArray, tape: MLXArray, keep: Int) -> MLXArray {
        let ssm = Qwen4ExpGDNFusedStep.tapeReplay(base: base, tape: tape, keep: keep)
        let record = Record(ssm: ssm, base: base, tape: tape, keep: keep)
        lock.withLock {
            records = records.filter { $0.value.ssm != nil }
            records[ObjectIdentifier(ssm)] = record
        }
        return ssm
    }
}

/// The window launch with a replay tape in place of any state write: one row,
/// the stacked launch's source with the stack writes removed, each
/// position's deltas, normalized keys and decay written instead, and the
/// input state first advanced by the previous tape's kept positions with the
/// step's own state operations.
extension Qwen4ExpGDNFusedStep {
    struct TapeOutput {
        /// `[1, S, HV, 128]`: the gated-norm output.
        let normed: MLXArray
        /// `[1, S, K-1, C]`: the conv state after each position.
        let convStack: MLXArray
        /// `[1, S, HV, Qwen4ExpGDNTape.width]` FP32: each position's value-row
        /// deltas, normalized keys (as FP32) and decay.
        let tape: MLXArray
        /// `[1, HV, 128, 128]` FP32: `base` after the first `keep` positions
        /// of the previous tape. Written only when `keep > 0`.
        let start: MLXArray
    }

    private struct TapeStepLaunchKey: Hashable {
        let keyHeads: Int
        let valueHeads: Int
        let channels: Int
        let steps: Int
        let rowsPerSimdgroup: Int
    }

    private struct TapeReplayLaunchKey: Hashable {
        let valueHeads: Int
        let rowsPerSimdgroup: Int
    }

    private static let tapeLaunchLock = NSLock()
    nonisolated(unsafe) private static var tapeStepLaunchCache:
        [TapeStepLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var tapeReplayLaunchCache:
        [TapeReplayLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var keepScalarCache: [Int: MLXArray] = [:]

    private static func cachedKeepScalar(_ keep: Int) -> MLXArray {
        tapeLaunchLock.withLock {
            if let cached = keepScalarCache[keep] { return cached }
            let array = MLXArray([Int32(keep)])
            if keepScalarCache.count < 32 { keepScalarCache[keep] = array }
            return array
        }
    }

    /// The window step of one row whose state is `base` advanced by the first
    /// `keep` positions of `tape` (`keep` 0: `base` itself). Every output
    /// value is the stacked launch's for that state; nil where not covered.
    static func tapeStep(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, convWeight: MLXArray, base: MLXArray, tape: MLXArray?,
        keep: Int, aLog: MLXArray, dtBias: MLXArray, qScale: MLXArray,
        normWeight: MLXArray, eps: Float, keyHeads: Int, valueHeads: Int
    ) -> TapeOutput? {
        guard let kernel = tapeKernel, keep >= 0, qkv.ndim == 3, qkv.dim(0) == 1,
            convState.ndim == 3, convState.dim(0) == 1, convState.dim(1) == 3,
            convState.dim(2) == qkv.dim(2), convState.dtype == .bfloat16,
            base.ndim == 4, base.dim(0) == 1, base.dim(1) == valueHeads,
            base.dim(2) == 128, base.dim(3) == 128, base.dtype == .float32,
            eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: convWeight, aLog: aLog,
                dtBias: dtBias, qScale: qScale, normWeight: normWeight,
                keyHeads: keyHeads, valueHeads: valueHeads)
        else { return nil }
        // `keep` 0 reads no tape: `base` stands in for the input.
        let tapeInput: MLXArray
        if keep > 0 {
            guard let tape, tape.ndim == 4, tape.dim(0) == 1, keep <= tape.dim(1),
                tape.dim(2) == valueHeads, tape.dim(3) == Qwen4ExpGDNTape.width,
                tape.dtype == .float32
            else { return nil }
            tapeInput = tape
        } else {
            tapeInput = base
        }
        let steps = qkv.dim(1)
        let channels = qkv.dim(2)
        let rps = rowsPerSimdgroup
        let epsilon = ResidualRMSNorm.Constants.shared.epsilon(eps)
        let key = TapeStepLaunchKey(
            keyHeads: keyHeads, valueHeads: valueHeads, channels: channels,
            steps: steps, rowsPerSimdgroup: rps)
        let launch = tapeLaunchLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let cached = tapeStepLaunchCache[key] { return cached }
            let built = kernel.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HK", keyHeads), ("HV", valueHeads),
                    ("C", channels), ("S", steps), ("RPS", rps),
                ],
                grid: (32, 128 / rps, valueHeads),
                threadGroup: (32, 128 / rps, 1),
                outputShapes: [
                    [1, steps, valueHeads, 128], [1, steps, 3, channels],
                    [1, steps, valueHeads, Qwen4ExpGDNTape.width], [1, valueHeads, 128, 128],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .float32])
            if tapeStepLaunchCache.count < 64 { tapeStepLaunchCache[key] = built }
            return built
        }
        let outputs = launch([
            qkv, z, a, b, convState, convWeight, base, aLog, dtBias, qScale.reshaped([1]),
            normWeight, epsilon, tapeInput, cachedKeepScalar(keep),
        ])
        return TapeOutput(
            normed: outputs[0], convStack: outputs[1], tape: outputs[2], start: outputs[3])
    }

    /// `base` `[1, HV, 128, 128]` FP32 after the first `keep` positions of
    /// `tape`: the state the stacked launch writes at index `keep - 1`.
    static func tapeReplay(base: MLXArray, tape: MLXArray, keep: Int) -> MLXArray {
        let valueHeads = base.dim(1)
        let rps = rowsPerSimdgroup
        let key = TapeReplayLaunchKey(valueHeads: valueHeads, rowsPerSimdgroup: rps)
        let launch = tapeLaunchLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let cached = tapeReplayLaunchCache[key] { return cached }
            let built = tapeReplayKernel.prepare(
                template: [("HV", valueHeads), ("RPS", rps)],
                grid: (32, 128 / rps, valueHeads),
                threadGroup: (32, 128 / rps, 1),
                outputShapes: [[1, valueHeads, 128, 128]], outputDTypes: [.float32])
            if tapeReplayLaunchCache.count < 64 { tapeReplayLaunchCache[key] = built }
            return built
        }
        return launch([base, tape, cachedKeepScalar(keep)])[0]
    }

    /// The stacked launch's state operations for one kept position, in
    /// order: `state * g` (no contraction, as in the step), then
    /// `state + k * delta` (the step's expression).
    static let tapeReplayLoop = """
          for (int t = 0; t < keep_prev; ++t) {
            const device float* tp = tape_in + (size_t(t) * HV + hv) * TW;
            const float g_p = tp[2 * D];
            for (int r = 0; r < RPS; ++r) {
              const float delta_p = tp[sg + NSG * uint(r)];
              {
                #pragma clang fp reassociate(off)
                #pragma clang fp contract(off)
                for (int i = 0; i < n_per_t; ++i) {
                  state[r][i] = state[r][i] * g_p;
                }
              }
              for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * dk_idx + i;
                state[r][i] = state[r][i] + tp[D + s_idx] * delta_p;
              }
            }
          }

        """

    static let tapeDeltaAnchor = "auto delta = (tv[s * D + dv_idx] - kv_mem[r]) * beta_v;"
    static let tapeDeltaStore =
        "\n              if (lane == 0) {"
        + "\n                tape_out[((size_t(bb) * S + s) * HV + hv) * TW + dv_idx] = delta;"
        + "\n              }"

    static let tapeKeysAnchor = "// gated_delta_step over the positions"
    static let tapeKeysStore = """
        {
          // Qwen4ExpGDNTape: the window's normalized keys (as FP32, the same
          // values) and decays; each value row's delta is written below.
          const uint t_lin = sg * 32 + lane;
          for (uint e = t_lin; e < uint(S) * uint(D); e += NSG * 32) {
            const uint ts = e / uint(D);
            const uint tj = e % uint(D);
            tape_out[((size_t(bb) * S + ts) * HV + hv) * TW + D + tj] =
                static_cast<float>(tk[ts * D + tj]);
          }
          if (t_lin < uint(S)) {
            tape_out[((size_t(bb) * S + t_lin) * HV + hv) * TW + 2 * D] = tg_g[t_lin];
          }
        }

        """

    static let tapeReplayAnchor = "for (int s = 0; s < S; ++s) {"
    static let tapeReplayPrologue = """
        {
          // Qwen4ExpGDNTape: the input state advanced by the previous
          // window's first keep_n[0] positions; written once to `start`.
          const int keep_prev = keep_n[0];
        \(tapeReplayLoop)
          if (keep_prev > 0) {
            for (int r = 0; r < RPS; ++r) {
              const uint dv_p = sg + NSG * uint(r);
              *((device float4*)(start + ((size_t(bb) * HV + hv) * D + dv_p) * D
                  + n_per_t * dk_idx)) =
                  float4(state[r][0], state[r][1], state[r][2], state[r][3]);
            }
          }
        }

        """

    /// `source` with the state stack replaced by the tape (`vecStateLoad`'s
    /// read, the same values); nil if the source moved (the tape is then off).
    static let tapeSource: String? = {
        let edits: [(String, String)] = [
            (stateLoad, vecStateLoad),
            (stateStore, ""),
            ("= state_stack", "= tape_out"),
            (tapeDeltaAnchor, tapeDeltaAnchor + tapeDeltaStore),
            (tapeKeysAnchor, tapeKeysStore + tapeKeysAnchor),
            (tapeReplayAnchor, tapeReplayPrologue + tapeReplayAnchor),
        ]
        var out = source
        for (old, new) in edits {
            guard out.components(separatedBy: old).count == 2 else { return nil }
            out = out.replacingOccurrences(of: old, with: new)
        }
        return "constexpr int TW = \(Qwen4ExpGDNTape.width);\n" + out
    }()

    private static let tapeKernel: MLXFast.MLXFastKernel? = tapeSource.map { body in
        MLXFast.metalKernel(
            name: "qwen4_gdn_window_step_tape",
            inputNames: [
                "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                "nw", "eps", "tape_in", "keep_n",
            ],
            outputNames: ["y", "conv_stack", "tape_out", "start"],
            source: body, header: header, ensureRowContiguous: false)
    }

    static let tapeReplaySource = """
        constexpr int D = 128;
        constexpr int TW = \(Qwen4ExpGDNTape.width);
        constexpr int n_per_t = D / 32;
        constexpr uint NSG = uint(D / RPS);
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint hv = threadgroup_position_in_grid.z;
        const uint dk_idx = lane;
        const int keep_prev = keep_n[0];
        float state[RPS][n_per_t];
        for (int r = 0; r < RPS; ++r) {
          const uint dv_p = sg + NSG * uint(r);
          for (int i = 0; i < n_per_t; ++i) {
            state[r][i] = base[(size_t(hv) * D + dv_p) * D + n_per_t * dk_idx + i];
          }
        }
        \(tapeReplayLoop)
        for (int r = 0; r < RPS; ++r) {
          const uint dv_p = sg + NSG * uint(r);
          *((device float4*)(replayed + (size_t(hv) * D + dv_p) * D + n_per_t * dk_idx)) =
              float4(state[r][0], state[r][1], state[r][2], state[r][3]);
        }
        """

    private static let tapeReplayKernel = MLXFast.metalKernel(
        name: "qwen4_gdn_tape_replay", inputNames: ["base", "tape_in", "keep_n"],
        outputNames: ["replayed"], source: tapeReplaySource, ensureRowContiguous: true)
}

extension Qwen35GatedDeltaNet {
    /// `qwen4DeferredVerify`'s window (projections done, `state` the input)
    /// on the tape launch: the same output, staged as a compact prefix replay
    /// whose commits keep lazy replays. Nil where not covered (the deferred
    /// launch runs).
    func qwen4TapeVerify(
        qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        state: CBv2RecurrentLayerState?, modelLayerIndex: Int,
        evaluation: CBv2RecurrentStateEvaluation
    ) -> MLXArray? {
        guard Qwen4ExpGDNTape.isEnabled, qkv.ndim == 3, qkv.dim(0) == 1,
            Qwen4ExpGDNTape.checkedPositions.contains(qkv.dim(1)),
            let convState = state?.conv, let ssm = state?.ssm
        else { return nil }
        let S = qkv.dim(1)
        // A state kept from a tape: this launch replays its positions itself.
        let record = Qwen4ExpGDNTape.record(for: ssm)
        guard
            let step = Qwen4ExpGDNFusedStep.tapeStep(
                qkv: qkv, z: z, a: a, b: b, convState: convState,
                convWeight: conv1d.weight, base: record?.base ?? ssm, tape: record?.tape,
                keep: record?.keep ?? 0, aLog: aLog, dtBias: dtBias,
                qScale: Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k,
                normWeight: norm.weight, eps: norm.eps,
                keyHeads: numKHeads, valueHeads: numVHeads)
        else { return nil }
        // The window's start state: the replayed one, or `ssm` itself.
        let start = record == nil ? ssm : step.start
        let tape = step.tape
        let convStack = step.convStack.reshaped(S, convKernelSize - 1, convDim)
        let written = record == nil ? [convStack, tape] : [convStack, tape, start]
        let retained = [convStack, tape, start]
        let writtenBytes = written.reduce(0) { $0 + $1.nbytes }
        let retainedBytes = retained.reduce(0) { $0 + $1.nbytes }
        do {
            // No final state is written: `finalSSM` is the tape (a root
            // only); both commits keep `start` replayed through `keep`.
            try evaluation.stagePrefixReplay(
                modelLayerIndex: modelLayerIndex, positions: S,
                finalConv: convStack[(S - 1) ..< S], finalSSM: tape,
                materializedByteCount: writtenBytes, evaluationRoots: written,
                strictReplayRetainedByteCount: retainedBytes,
                strictReplayRetainedRoots: retained,
                fullAcceptanceRetainedByteCount: retainedBytes,
                fullAcceptanceRetainedRoots: retained,
                fullAcceptance: {
                    CBv2RecurrentLayerState(
                        conv: convStack[(S - 1) ..< S],
                        ssm: Qwen4ExpGDNTape.keptState(base: start, tape: tape, keep: S))
                },
                replay: { keep in
                    CBv2RecurrentLayerState(
                        conv: convStack[(keep - 1) ..< keep],
                        ssm: Qwen4ExpGDNTape.keptState(base: start, tape: tape, keep: keep))
                })
        } catch {
            preconditionFailure(
                "Qwen4 GDN tape stage failed at layer \(modelLayerIndex): \(error)")
        }
        return qwen4TapeOutProjection(step.normed.reshaped(1, S, -1))
    }

    /// `qwen4DeferredVerify`'s out projection: the narrow tile where it takes
    /// the call, else the affine fusion.
    private func qwen4TapeOutProjection(_ x: MLXArray) -> MLXArray {
        if qwen4NarrowTile,
            let narrow = Qwen4ExpNarrowProjection.apply(outProj, x, role: .outProjection)
        {
            return narrow
        }
        return Qwen4ExpAffineQMM.apply(outProj, x, tile: qwen4Tile ? true : nil)
    }

    /// Load-time self-check of the tape launches on this layer's weights: two
    /// chained windows (the second replaying the first's kept positions)
    /// against the stacked launch, every output and kept state bit for bit.
    func qwen4TapeSelfCheck() -> Bool {
        guard qkNormalization == .qwen4L2, norm.gateActivation == .sigmoid,
            conv1d.bias == nil, headVDim == 128, headKDim == 128
        else { return false }
        let qScale = Qwen35DecodeFusions.qkScales(headDim: headKDim, dtype: .bfloat16).k
        func normal(_ shape: [Int], _ seed: UInt64) -> MLXArray {
            MLXRandom.normal(shape, key: MLXRandom.key(seed)).asType(.bfloat16)
        }
        func stacked(
            _ seed: UInt64, _ steps: Int, conv: MLXArray, ssm: MLXArray
        ) -> Qwen4ExpGDNFusedStep.Output? {
            Qwen4ExpGDNFusedStep.apply(
                qkv: normal([1, steps, convDim], seed), z: normal([1, steps, numVHeads, 128], seed + 1),
                a: normal([1, steps, numVHeads], seed + 2), b: normal([1, steps, numVHeads], seed + 3),
                convState: conv, convWeight: conv1d.weight, ssm: ssm, aLog: aLog, dtBias: dtBias,
                qScale: qScale, normWeight: norm.weight, eps: norm.eps,
                keyHeads: numKHeads, valueHeads: numVHeads)
        }
        func taped(
            _ seed: UInt64, _ steps: Int, conv: MLXArray, base: MLXArray, tape: MLXArray?,
            keep: Int
        ) -> Qwen4ExpGDNFusedStep.TapeOutput? {
            Qwen4ExpGDNFusedStep.tapeStep(
                qkv: normal([1, steps, convDim], seed), z: normal([1, steps, numVHeads, 128], seed + 1),
                a: normal([1, steps, numVHeads], seed + 2), b: normal([1, steps, numVHeads], seed + 3),
                convState: conv, convWeight: conv1d.weight, base: base, tape: tape, keep: keep,
                aLog: aLog, dtBias: dtBias, qScale: qScale, normWeight: norm.weight,
                eps: norm.eps, keyHeads: numKHeads, valueHeads: numVHeads)
        }
        func same(_ x: MLXArray, _ y: MLXArray) -> Bool {
            guard x.shape == y.shape, x.dtype == y.dtype, x.dtype.size == 2 || x.dtype.size == 4
            else { return false }
            let bits: DType = x.dtype.size == 4 ? .uint32 : .uint16
            return notEqual(x.view(dtype: bits), y.view(dtype: bits))
                .asType(.int32).sum().item(Int.self) == 0
        }
        func kept(_ stack: MLXArray, _ keep: Int) -> MLXArray {
            stack[0..., (keep - 1) ..< keep].reshaped(1, numVHeads, 128, 128)
        }
        do {
            return try MLX.withError { errors -> Bool in
                for steps in Qwen4ExpGDNTape.checkedPositions.reversed() {
                    let seed = UInt64(9_500 - 100 * steps)
                    let conv0 = normal([1, convKernelSize - 1, convDim], seed + 4)
                    let ssm0 =
                        MLXRandom.normal([1, numVHeads, 128, 128], key: MLXRandom.key(seed + 5))
                        * Float(0.05)
                    // Window 1 from a plain state.
                    guard let ref1 = stacked(seed, steps, conv: conv0, ssm: ssm0),
                        let tape1 = taped(seed, steps, conv: conv0, base: ssm0, tape: nil, keep: 0)
                    else { return false }
                    var pairs: [(MLXArray, MLXArray)] = [
                        (ref1.normed, tape1.normed), (ref1.convStack, tape1.convStack),
                    ]
                    for keep in 1 ... steps {
                        pairs.append(
                            (
                                kept(ref1.stateStack, keep),
                                Qwen4ExpGDNFusedStep.tapeReplay(
                                    base: ssm0, tape: tape1.tape, keep: keep)
                            ))
                    }
                    // Window 2 from window 1's state after `keep` positions,
                    // the tape launch replaying them itself.
                    let keep = steps - 1
                    let conv1 = ref1.convStack[0..., (keep - 1) ..< keep]
                        .reshaped(1, convKernelSize - 1, convDim)
                    guard
                        let ref2 = stacked(
                            seed + 10, steps, conv: conv1, ssm: kept(ref1.stateStack, keep)),
                        let tape2 = taped(
                            seed + 10, steps, conv: conv1, base: ssm0, tape: tape1.tape,
                            keep: keep)
                    else { return false }
                    pairs.append(contentsOf: [
                        (ref2.normed, tape2.normed), (ref2.convStack, tape2.convStack),
                        (kept(ref1.stateStack, keep), tape2.start),
                        (
                            kept(ref2.stateStack, steps),
                            Qwen4ExpGDNFusedStep.tapeReplay(
                                base: tape2.start, tape: tape2.tape, keep: steps)
                        ),
                    ])
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    eval(pairs.flatMap { [$0.0, $0.1] })
                    try errors.check()
                    for (x, y) in pairs where !same(x, y) { return false }
                    try errors.check()
                }
                return true
            }
        } catch {
            return false
        }
    }
}

extension Qwen4ExpTextModel {
    /// The GDN tape launches' self-check (one GDN layer's weights cover every
    /// layer's shapes). Verify windows keep the deferred fold unless it
    /// passes. Only where the deferred state itself is active.
    func prepareGDNTapeSelfCheck() {
        guard Qwen4ExpGDNTape.enabledByEnvironment, Qwen4ExpGDNDeferred.verified,
            let gdn = model.layers.first(where: { $0.linearAttn != nil })?.linearAttn
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        let ok = gdn.qwen4TapeSelfCheck()
        Qwen4ExpGDNTape.markVerified(ok)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let outcome = ok ? "ok" : "mismatched (verify windows keep the deferred fold)"
        let message =
            "[qwen4-gdn-tape] load-time self-check: \(outcome), "
            + "\(String(format: "%.0f", ms)) ms\n"
        FileHandle.standardError.write(Data(message.utf8))
    }
}
