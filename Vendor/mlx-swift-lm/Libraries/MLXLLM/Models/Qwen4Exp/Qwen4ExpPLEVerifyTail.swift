// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Compact rectangular PLE histories. See pennyleans' e53c64c7 for the
// fused tail and 0xplemonade's 5bf5c09d for diagonal channel packing.
// DARKBLOOM_QWEN4_PLE_VERIFY_TAPE=0 keeps the existing capture path.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct Qwen4ExpPLEVerifyTail {
    private typealias Launch = MLXFast.MLXFastKernel.Launch
    private weak var owner: Conv1d?
    private let stream = StreamOrDevice.default
    private let channels: Int
    private let weight: MLXArray
    private let identity: UInt
    private let launches: [Launch]

    private struct Input {
        let hidden: MLXArray
        let gated: MLXArray
        let normed: MLXArray
        let state: MLXArray
        let history: MLXArray
    }

    private static func weightID(_ x: MLXArray) -> UInt? {
        var id: UInt = 0
        var valid = false
        guard _mlx_array_constant_cache_identity(&id, &valid, x.ctx) == 0, valid else { return nil }
        return id
    }

    private func run(_ x: Input, _ conv: Conv1d) -> [MLXArray]? {
        guard x.hidden.ndim == 3, x.hidden.dim(0) == 1, x.hidden.dim(2) == channels,
            (2 ... 4).contains(x.hidden.dim(1)), x.hidden.dtype == .bfloat16,
            x.gated.dtype == .bfloat16, x.gated.shape == x.hidden.shape,
            x.normed.dtype == .bfloat16, x.normed.shape == x.hidden.shape,
            x.state.dtype == .bfloat16, x.state.shape == [1, 9, channels],
            x.history.dtype == .int64, x.history.shape == [1, x.hidden.dim(1) + 2],
            stream == .default, Device.defaultDevice().deviceType == .gpu,
            owner === conv, Self.weightID(conv.weight) == identity
        else { return nil }
        let w = x.hidden.dim(1)
        let y = launches[w - 2]([x.state, x.normed, weight, x.gated, x.hidden, x.history])
        guard y.count == 3, y[0].shape == x.hidden.shape, y[0].dtype == .bfloat16,
            y[1].shape == [1, w + 8, channels], y[1].dtype == .bfloat16,
            y[2].shape == [w, 1, 1, 2], y[2].dtype == .float32
        else { return nil }
        return y
    }

    // Prefix k consumes rows k-1 ... k+7 of a contiguous 8+w row tape.
    // The overlapping read-only view spans exactly that allocation.
    private func stack(_ tape: MLXArray, _ w: Int) -> MLXArray {
        asStrided(tape, [w, 9, channels], strides: [channels, channels, 1])
    }

    func apply(
        hidden: MLXArray, gated: MLXArray, normed: MLXArray, state: MLXArray,
        history: MLXArray, conv1d: Conv1d, evaluation: CBv2RecurrentStateEvaluation, layer: Int
    ) -> MLXArray? {
        let x = Input(hidden: hidden, gated: gated, normed: normed, state: state, history: history)
        guard let y = run(x, conv1d) else { return nil }
        let w = hidden.dim(1)
        let tape = y[1]
        let ids = y[2]
        do {
            if Qwen4ExpGDNDeferred.active(positions: w) {
                let roots = [tape, ids]
                let bytes = tape.nbytes + ids.nbytes
                try evaluation.stagePrefixReplay(
                    modelLayerIndex: layer, positions: w,
                    finalConv: tape[0..., (w - 1)..., 0...], finalSSM: ids[(w - 1) ..< w],
                    materializedByteCount: bytes, evaluationRoots: roots,
                    strictReplayRetainedByteCount: bytes, strictReplayRetainedRoots: roots,
                    fullAcceptanceRetainedByteCount: bytes, fullAcceptanceRetainedRoots: roots,
                    replay: { keep in
                        CBv2RecurrentLayerState(
                            conv: tape[0..., (keep - 1) ..< (keep + 8), 0...],
                            ssm: ids[(keep - 1) ..< keep])
                    })
                if Qwen4ExpGDNDeferred.pricedReplay { evaluation.noteDirectReplayLayer() }
            } else {
                try evaluation.stageCaptured(
                    modelLayerIndex: layer, conv: stack(tape, w), ssm: ids, positions: w)
            }
        } catch {
            preconditionFailure("Qwen4 PLE verify stage failed at layer \(layer): \(error)")
        }
        return y[0]
    }

    private func reference(_ x: Input, _ conv: Conv1d, promoted: Bool) -> [MLXArray] {
        let w = x.hidden.dim(1)
        let row = x.history[0 ..< 1].asType(.float32)
        let ssm = concatenated(
            (1 ... w).map { row[0..., $0 ..< ($0 + 2)] }, axis: 0
        ).reshaped([w, 1, 1, 2])
        if promoted {
            guard
                let fast = Qwen4ExpPLEConvKernel.applyCaptured(
                    hidden: x.hidden, gated: x.gated, normed: x.normed, convState: x.state,
                    conv1d: conv, shortConvStateLen: 9, convDilation: 3, addResidual: true)
            else { return [] }
            return [fast.output, fast.convStacks.reshaped([w, 9, channels]), ssm]
        }
        let joined = concatenated([x.state, x.normed], axis: 1)
        let output = Qwen4ExpPLEFusedChains.residualTail(
            hidden: x.hidden, gated: x.gated, conv: conv(joined))
        let states = concatenated(
            (1 ... w).map { joined[0 ..< 1, $0 ..< ($0 + 9), 0...] }, axis: 0)
        return [output, states, ssm]
    }

    static func prepare(_ layer: Qwen4ExpPLELayer, promoted: Bool) -> Self? {
        let conv = layer.conv1d
        let channels = conv.groups
        guard Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PLE_VERIFY_TAPE"),
            Qwen4ExpPLEConvKernel.enabledByEnvironment, !layer.pleEmbedding.mmap,
            Device.defaultDevice().deviceType == .gpu, Qwen4ExpDecodeProfile.dumpDirectory == nil,
            Qwen4ExpStageRepeat.spec == nil, layer.tables.contextLen == 2,
            layer.shortConvStateLen == 9, layer.convDilation == 3,
            ObjectIdentifier(type(of: conv)) == ObjectIdentifier(Conv1d.self),
            channels == layer.hcCount * layer.hiddenSize, channels >= 256, channels % 256 == 0,
            channels <= Int(Int32.max) / 12, conv.stride == 1, conv.padding == 0,
            conv.dilation == 3,
            conv.bias == nil, conv.weight.shape == [channels, 4, 1], conv.weight.dtype == .bfloat16,
            let id = weightID(conv.weight)
        else { return nil }
        return try? withError { error -> Self? in
            var copy = mlx_array_new()
            guard mlx_array_set(&copy, conv.weight.ctx) == 0 else { return nil }
            let launches = (2 ... 4).map { w in
                kernel.prepare(
                    grid: (channels * 4, 1, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[1, w, channels], [1, w + 8, channels], [w, 1, 1, 2]],
                    outputDTypes: [.bfloat16, .bfloat16, .float32])
            }
            let plan = Self(
                owner: conv, channels: channels, weight: MLXArray(copy), identity: id,
                launches: launches)
            try error.check()
            var inputs = [Input]()
            let ids: [Int64] = [248_044, 65_537, 0, 248_319, 11, 42]
            for w in 2 ... 4 {
                func data(_ rows: Int, _ offset: Int) -> MLXArray {
                    let scale: Float = [0.125, 1, 4][w - 2]
                    let key = MLXRandom.key(UInt64(0x504C_5700 + 4 * w + offset))
                    return (MLXRandom.normal([1, rows + 1, channels], key: key) * scale)
                        .asType(.bfloat16)[0..., 1..., 0...]
                }
                let hidden = data(w, 0)
                let x = Input(
                    hidden: hidden, gated: w == 3 ? -hidden : data(w, 1),
                    normed: data(w, 2), state: data(9, 3),
                    history: MLXArray(Array(ids.prefix(w + 2))).reshaped(1, w + 2))
                inputs.append(x)
            }
            try error.check()
            let arrays = inputs.flatMap { [$0.hidden, $0.gated, $0.normed, $0.state, $0.history] }
            try checkedEval([plan.weight] + arrays)

            // Include the read-only stack view in both qualification and timing,
            // even though prefix replay only needs the backing storage.
            func candidate(_ x: Input) -> [MLXArray] {
                guard let y = plan.run(x, conv) else { return [] }
                return [y[0], plan.stack(y[1], x.hidden.dim(1)), y[2]]
            }
            var checks = [MLXArray]()
            for x in inputs {
                let actual = candidate(x)
                guard actual.count == 3 else { return nil }
                for fast in promoted ? [false, true] : [false] {
                    let expected = plan.reference(x, conv, promoted: fast)
                    try error.check()
                    guard expected.count == 3 else { return nil }
                    for (a, b) in zip(actual, expected) {
                        guard a.shape == b.shape, a.dtype == b.dtype else { return nil }
                        let bits: DType = a.dtype == .bfloat16 ? .uint16 : .uint32
                        checks.append(arrayEqual(a.view(dtype: bits), b.view(dtype: bits)))
                    }
                }
            }
            try error.check()
            guard checks.allSatisfy({ $0.size == 1 && $0.dtype == .bool }) else { return nil }
            try checkedEval(checks)
            guard checks.allSatisfy({ $0.item(Bool.self) }) else { return nil }

            // One mixed-width trial per competitor, including both state outputs.
            // Test the stock route separately only if the fused one was beaten.
            func wins(_ fast: Bool) throws -> Bool {
                try Qwen4ExpKernelChoice.preferAlternative(
                    "PLE verify tape vs \(fast ? "fused" : "conv1d")", outputs: 3
                ) { alternative, i in
                    let x = inputs[i]
                    if alternative { return candidate(x) }
                    return plan.reference(x, conv, promoted: fast)
                }
            }
            if promoted, !(try wins(true)) { return nil }
            return try wins(false) ? plan : nil
        }
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_ple_verify_tape",
        inputNames: ["state", "normed", "weight", "gated", "hidden", "history"],
        outputNames: ["out", "tape", "ssm"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint sg = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            const uint x = sg * 32u + lane;
            const uint w = uint(normed_shape[1]);
            const uint C = uint(normed_shape[2]);
            // Four threads per channel. Copy old rows 1...8 once.
            tape[x] = state[C + x];
            tape[4 * C + x] = state[5 * C + x];
            if (x < 2 * w) ssm[x] = float(history[1 + x / 2 + x % 2]);

            // Steel's 8x8 FP32 fragments. A row and the matching B column
            // hold one channel's four taps in slots 0...3. Only their
            // diagonal product is used. Reuse the weights across the window.
            const uint first = sg * 8u;
            const uint row = ((lane / 4u) & 4u) + ((lane / 2u) % 4u);
            const uint col = ((lane / 4u) & 2u) * 2u + (lane % 2u) * 2u;
            metal::simdgroup_matrix<float, 8, 8> a, b, zero, partial, result;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
              b.thread_elements()[j] = row < 4 ? float(weight[4 * (first + col + j) + row]) : 0.0f;
              zero.thread_elements()[j] = 0.0f;
            }

            // Give eight lanes to each output position. Invert Steel's
            // coordinate map to find the lane owning diagonal (d, d).
            const uint d = lane % 8u;
            const uint slot = lane / 8u;
            const ushort src = ushort((d / 4u) * 24u + (d % 4u) * 2u + ((d / 2u) & 1u));
            float acc = 0.0f;
            for (uint t = 0; t < w; ++t) {
              #pragma clang loop unroll(full)
              for (uint j = 0; j < 2; ++j) {
                const uint k = col + j;
                const uint pos = t + 3u * k;
                a.thread_elements()[j] = k >= 4 ? 0.0f : float(
                    pos < 9 ? state[pos * C + first + row] : normed[(pos - 9) * C + first + row]);
              }
              simdgroup_multiply_accumulate(partial, a, b, zero);
              simdgroup_multiply_accumulate(result, zero, zero, partial);
              const float diag = simd_shuffle(result.thread_elements()[row % 2u], src);
              if (slot == t) acc = diag;
            }
            if (slot < w) {
              #pragma clang fp reassociate(off)
              #pragma clang fp contract(off)
              const uint i = slot * C + first + d;
              const bfloat16_t cv = bfloat16_t(acc);
              auto y = 1 / (1 + metal::precise::exp(metal::abs(cv)));
              const bfloat16_t sig = (cv < 0) ? y : 1 - y;
              const bfloat16_t swish = cv * sig;
              const bfloat16_t ple = gated[i] + swish;
              out[i] = hidden[i] + ple;
              tape[8 * C + i] = normed[i];
            }
            """,
        header: """
            #include <metal_simdgroup>
            #include <metal_simdgroup_matrix>

            """,
        ensureRowContiguous: true)
}
