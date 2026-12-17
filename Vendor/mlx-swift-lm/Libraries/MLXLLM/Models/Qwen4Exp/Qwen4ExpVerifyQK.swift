// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Short-window version of the dense fold (9645f270). Uses the packed
// activation and factor reads of Qwen4ExpVerifyTile8 (8a98ec89) and the
// arithmetic of Qwen4ExpQSAQKKernel. MLX is Copyright © 2023 Apple Inc.
// and licensed under the MIT license.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// A zero-copy snapshot keeps the MLX descriptor identity from being
/// recycled after a module update. The mutable Swift wrapper can be rebound
/// repeatedly and is therefore insufficient as a stand-alone cache key.
struct Qwen4ExpArrayBinding {
    private let snapshot: MLXArray
    private let identity: UInt

    private static func identifier(_ x: MLXArray) -> UInt? {
        var id: UInt = 0
        var valid = false
        guard _mlx_array_constant_cache_identity(&id, &valid, x.ctx) == 0, valid else { return nil }
        return id
    }

    init?(_ value: MLXArray) {
        guard let id = Self.identifier(value) else { return nil }
        var copy = mlx_array_new()
        guard mlx_array_set(&copy, value.ctx) == 0 else {
            mlx_array_free(copy)
            return nil
        }
        snapshot = MLXArray(copy)
        identity = id
    }

    func matches(_ live: MLXArray) -> Bool {
        withExtendedLifetime(snapshot) { Self.identifier(live) == identity }
    }
}

final class Qwen4ExpVerifyQK {
    private static let schedules: [Bool] = {
        let environment = Qwen4ExpEnvironment.snapshot
        guard Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
            "DARKBLOOM_QWEN4_VERIFY_TILE8", environment: environment),
            Qwen4ExpInlineMTPAssistant.enabledUnlessOff(
                "DARKBLOOM_QWEN4_VERIFY_TILE8_SHUFFLE", environment: environment)
        else { return [] }
        switch environment["DARKBLOOM_QWEN4_VERIFY_QK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "auto"
        {
        case "auto", "on", "yes", "true", "1": return [false, true]
        case "tile": return [false]
        case "head": return [true]
        default: return []
        }
    }()

    private static let quiet =
        !Qwen4ExpDecodeProfile.evaluatingHooksArmed && !Qwen4ExpDecodeProfile.coarseEnabled()
        && Qwen4ExpDecodeProfile.dumpDirectory == nil
        && Qwen4ExpDecodeProfile.dumpStagesPosition == nil && Qwen4ExpStageRepeat.spec == nil
        && !Qwen4ExpInlineMTPAssistant.forceSerialVerification
        && !Qwen4ExpInlineMTPAssistant.forceDoubleForward

    private static func enabled(_ width: Int) -> Bool {
        quiet && !schedules.isEmpty && (2 ... 4).contains(width)
            && Qwen4ExpFusions.isEnabled && Qwen4ExpDenseIndexKeyOnly.isEnabled
            && Qwen4ExpQSAProjectionFold.isEnabled && Qwen4ExpLocalTileFold.isEnabled
            && Qwen4ExpQSAQKKernel.isEnabled && Qwen4ExpRMSNormKernel.isEnabled
            && Qwen4ExpQSAQKKernel.contractOverride == nil
            && Qwen4ExpTileQMV.enabledInProcess && Qwen4ExpTileQMV.qsaFoldEnabledInProcess
            && Qwen4ExpAffineQMM.isEnabled() && Qwen4ExpAffineQMV.isEnabled()
            && width < Qwen4ExpAffineQMM.q8Floor()
            && (width != 2 || (Qwen4ExpAffineQMV.multiGroupedOverride
                ?? Qwen4ExpAffineQMV.multiGroupedEnabled))
            && Device.defaultDevice().deviceType == .gpu
    }

    struct Output {
        let queries, keys, values, index, gate: MLXArray

        var arrays: [MLXArray] { [queries, keys, values, index, gate] }
    }

    // A nonfinite scale or bias can compete with a NaN activation
    // inside the affine expression. Exclude these banks at preparation.
    fileprivate typealias Bindings = [ObjectIdentifier: [Qwen4ExpArrayBinding]]

    private static func appendWeights(
        _ layer: Qwen4ExpAttention, _ width: Int, _ normType: DType, to args: inout [MLXArray]
    ) -> Bool {
        guard layer.tileProjectionFold, layer.denseDecodeRead, layer.rope is RoPE,
            layer.attentionHeads == 16, layer.kvHeads == 2, layer.headDim == 256,
            layer.ropeDims == 64, layer.indexer.kvHeads == 1,
            layer.indexer.nHeads == 4, layer.indexer.headDim == 128,
            layer.qNorm.weight.shape == [256], layer.kNorm.weight.shape == [256],
            layer.qNorm.weight.dtype == normType, layer.kNorm.weight.dtype == normType,
            layer.qNorm.eps == layer.kNorm.eps,
            let key = layer.indexer.denseKeyOnlyLinear()
        else { return false }
        for (linear, n) in zip([layer.qProj, layer.kProj, layer.vProj, key], [8192, 512, 512, 128]) {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: width),
                (linear as? QuantizedLinear)?.globalScale == nil,
                p.bits == 8, p.groupSize == 64, p.weight.dtype == .uint32,
                p.weight.ndim == 2, p.weight.shape2 == (n, 512),
                p.scales.dtype == .bfloat16, p.scales.ndim == 2, p.scales.shape2 == (n, 32),
                p.biases.dtype == .bfloat16, p.biases.ndim == 2, p.biases.shape2 == (n, 32)
            else { return false }
            args.append(p.weight)
            args.append(p.scales)
            args.append(p.biases)
        }
        args.append(layer.qNorm.weight)
        args.append(layer.kNorm.weight)
        return true
    }

    private static func checkWeights(
        _ banks: [Qwen4ExpAttention], _ width: Int, _ normType: DType
    ) -> Bindings? {
        try? withError { fault -> Bindings? in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            var bindings = Bindings()
            for layer in banks {
                var arrays = [MLXArray]()
                guard appendWeights(layer, width, normType, to: &arrays) else { return nil }
                try fault.check()
                var flags = [MLXArray]()
                for array in arrays where array.dtype != .uint32 {
                    let finite = isFinite(array)
                    try fault.check()
                    let flag = all(finite)
                    try fault.check()
                    guard flag.size == 1, flag.dtype == .bool else { return nil }
                    flags.append(flag)
                }
                try checkedEval(flags)
                guard flags.allSatisfy({ $0.item(Bool.self) }) else { return nil }
                try fault.check()
                let pins = arrays.compactMap(Qwen4ExpArrayBinding.init)
                try fault.check()
                guard pins.count == arrays.count else { return nil }
                bindings[ObjectIdentifier(layer)] = pins
            }
            return bindings
        }
    }

    final class Window {
        let width: Int
        let whole: Bool
        let stream: StreamOrDevice
        let normType: DType
        let shapes: [[Int]]
        let launch: MLXFast.MLXFastKernel.Launch

        private let bindings: Bindings

        fileprivate init(_ w: Int, whole: Bool, normType: DType, bindings: Bindings) {
            width = w
            self.bindings = bindings
            self.whole = whole
            stream = .default
            self.normType = normType
            shapes = [
                whole ? [1, 16, w, 256] : [1, w, 16, 256],
                whole ? [1, 2, w, 256] : [1, w, 2, 256],
                [1, w, 2, 256], [1, w, 128], [1, w, 16, 256],
            ]
            let threads = whole ? 1024 : 64
            let groups = whole ? 37 : 9344 / 8
            launch = kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", w), ("WHOLE", whole)],
                grid: (groups * threads, 1, 1), threadGroup: (threads, 1, 1),
                outputShapes: shapes, outputDTypes: Array(repeating: .bfloat16, count: 5))
        }

        func apply(_ layer: Qwen4ExpAttention, _ x: MLXArray, cache: any CBv2AttendingLayerCache)
            -> Output?
        {
            guard let paged = cache as? PagedLayerCache, paged.rows.count == 1,
                paged.kind.attention == .full, !paged.kind.isBidirectional,
                paged.qwen4SerializesRectangularAttention, !paged.qwen4HasWriteFault,
                layer.indexer.tokenBudget >= width, paged.offset >= 0,
                paged.offset <= layer.indexer.tokenBudget - width,
                CBv2CertifiedTokenRequest.current == nil
            else { return nil }
            return project(layer, x, paged.positionOffsets)
        }

        // All four banks are current references. Never duplicate or concatenate
        // checkpoint payloads. The final bank is the existing raw-key view.
        fileprivate func project(
            _ layer: Qwen4ExpAttention, _ x: MLXArray, _ offsets: MLXArray,
            probeNorm: MLXArray? = nil
        ) -> Output?
        {
            guard stream == .default, x.ndim == 3, x.shape3 == (1, width, 2048),
                x.dtype == .bfloat16, offsets.dtype == .int32, offsets.shape == [1],
                let expected = bindings[ObjectIdentifier(layer)]
            else { return nil }
            var args = [x]
            args.reserveCapacity(18)
            guard appendWeights(layer, width, normType, to: &args) else { return nil }
            for i in expected.indices where !expected[i].matches(args[i + 1]) { return nil }
            if let probeNorm {
                args[13] = probeNorm
                args[14] = probeNorm
            }
            args += [
                Qwen4ExpRMSNormKernel.cachedScalar(layer.qNorm.eps), offsets,
                Qwen4ExpRMSNormKernel.cachedScalar(log2(layer.ropeBase)),
            ]
            // Pure graph construction. No cache reservation or evaluation
            // until the caller hands all five valid outputs to attention.
            return try? withError { fault -> Output? in
                let y = launch(args)
                try fault.check()
                guard y.count == 5 else { return nil }
                for i in y.indices where y[i].dtype != .bfloat16 || y[i].shape != shapes[i] {
                    return nil
                }
                let q, k: MLXArray
                if whole {
                    q = y[0]
                    k = y[1]
                } else {
                    guard let norm = Qwen4ExpQSAQKKernel.apply(
                        q: y[0], k: y[1], qWeight: args[13], kWeight: args[14],
                        eps: layer.qNorm.eps, offsets: offsets, rotaryDim: layer.ropeDims,
                        base: layer.ropeBase)
                    else { return nil }
                    try fault.check()
                    q = norm.queries
                    k = norm.keys
                    guard q.dtype == .bfloat16, q.shape == [1, 16, width, 256],
                        k.dtype == .bfloat16, k.shape == [1, 2, width, 256]
                    else { return nil }
                }
                return Output(
                    queries: q, keys: k, values: y[2].transposed(0, 2, 1, 3), index: y[3], gate: y[4])
            }
        }
    }

    private let lock = NSLock()
    private var generation: UInt = 0
    private var windows = [Int: Window]()

    func window(_ tokens: MLXArray) -> Window? {
        guard tokens.ndim == 2, tokens.dim(0) == 1, Self.enabled(tokens.dim(1))
        else { return nil }
        return lock.withLock { windows[tokens.dim(1)] }
    }

    func prepare(_ layers: [Qwen4ExpDecoderLayer], modelType: String) {
        let current = lock.withLock {
            windows.removeAll()
            generation &+= 1
            return generation
        }
        guard Qwen4ExpTileQMV.qsaFoldApplies(modelType: modelType) else { return }
        let widths = (2 ... 4).filter(Self.enabled)
        let stream = StreamOrDevice.default
        let banks = layers.compactMap(\.selfAttn)
        guard let width = widths.first, banks.count >= 3, let first = banks.first,
            first.qNorm.weight.dtype == .bfloat16 || first.qNorm.weight.dtype == .float32,
            let bindings = Self.checkWeights(banks, width, first.qNorm.weight.dtype),
            stream == .default
        else { return }
        // Each candidate is compared with stock before it can displace an
        // earlier winner. No retained bank payloads or calibration arrays.
        var selected = [Int: Window]()
        for width in widths {
            for whole in Self.schedules {
                let prior = selected[width]
                if let winner = Self.choose(
                    width, whole: whole, banks: banks, bindings: bindings, previous: prior)
                {
                    selected[width] = winner
                }
            }
        }
        lock.withLock {
            if current == generation && stream == .default { windows = selected }
        }
    }

    private static func choose(
        _ w: Int, whole: Bool, banks: [Qwen4ExpAttention], bindings: Bindings, previous: Window?
    ) -> Window? {
        try? withError { fault -> Window? in
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            let trial = Window(
                w, whole: whole, normType: banks[0].qNorm.weight.dtype, bindings: bindings)
            try fault.check()

            // The very routes used by dense target attention. Also test the
            // original single-column projection with each token in isolation.
            func reference(
                _ layer: Qwen4ExpAttention, _ x: MLXArray, _ offsets: MLXArray,
                singleton: Bool = false, probeNorm: MLXArray? = nil
            ) throws -> [MLXArray] {
                guard let key = layer.indexer.denseKeyOnlyLinear() else { return [] }
                let linears = [layer.qProj, layer.kProj, layer.vProj, key]
                let p: [MLXArray]
                if singleton {
                    var columns = [[MLXArray]]()
                    for t in 0 ..< w {
                        let column = x[0..., t ..< t + 1, 0...]
                        try fault.check()
                        guard let y = Qwen4ExpQSAProjectionFold.project(column, linears),
                            y.count == 4 else { return [] }
                        try fault.check()
                        columns.append(y)
                    }
                    p = (0 ..< 4).map { j in concatenated(columns.map { $0[j] }, axis: 1) }
                } else {
                    let result = w == 2
                        ? Qwen4ExpQSAProjectionFold.project(x, linears, tile: true)
                        : Qwen4ExpLocalTileFold.project(x, linears, tile: true)
                    guard let result, result.count == 4 else { return [] }
                    p = result
                }
                try fault.check()
                let q = p[0].reshaped(1, w, 16, 512)
                let k = p[1].reshaped(1, w, 2, 256)
                try fault.check()
                let split = q.split(parts: 2, axis: -1)
                try fault.check()
                guard split.count == 2, let qk = Qwen4ExpQSAQKKernel.apply(
                    q: split[0], k: k, qWeight: probeNorm ?? layer.qNorm.weight,
                    kWeight: probeNorm ?? layer.kNorm.weight,
                    eps: layer.qNorm.eps, offsets: offsets, rotaryDim: layer.ropeDims,
                    base: layer.ropeBase)
                else { return [] }
                try fault.check()
                let rawV = p[2].reshaped(1, w, 2, 256)
                try fault.check()
                let v = rawV.transposed(0, 2, 1, 3)
                try fault.check()
                return [qk.queries, qk.keys, v, p[3], split[1]]
            }

            var probes = [(MLXArray, MLXArray)]()
            for (i, factor) in [Float(0.5), 4, 0.01].enumerated() {
                let key = MLXRandom.key(UInt64(0x514b_5000 + 8 * w + i))
                let x = (MLXRandom.normal([1, w, 2048], key: key) * factor).asType(.bfloat16)
                probes.append((x, MLXArray([Int32([0, 511, 1023 - w][i])])))
                try fault.check()
            }
            var bits = [UInt16](repeating: 0x8000, count: w * 2048)
            for i in 0 ..< 16 { bits[i] = 0x7fc0 + UInt16(i) }
            bits[2048 + 255] = 0x7f80
            bits[2048 + 512] = 0xff80
            probes.append((MLXArray(bits, [1, w, 2048]).view(dtype: .bfloat16), MLXArray([Int32(31)])))
            try fault.check()
            let sampleIndices = [0, banks.count / 2, banks.count - 1]
            let sample = sampleIndices.map { banks[$0] }
            for i in 0 ... banks.count {
                let layer = banks[i % banks.count]
                let timedProbe = sampleIndices.firstIndex(of: i)
                let (x, offset) = probes[i == banks.count ? 3 : (timedProbe ?? i % 3)]
                guard let got = trial.project(layer, x, offset) else { return nil }
                let current = try reference(layer, x, offset)
                guard try Qwen4ExpGDNPrefill.sameBits(got.arrays, current) else { return nil }
                try fault.check()
                if timedProbe != nil {
                    let singles = try reference(layer, x, offset, singleton: true)
                    guard try Qwen4ExpGDNPrefill.sameBits(got.arrays, singles) else { return nil }
                    try fault.check()
                }
            }

            if whole {
                // Finite activations with distinct quiet NaNs for both
                // members of every rotated pair catch operand-order changes.
                // This synthetic vector is used only in the untimed probe.
                let payloads = (0 ..< 256).map { UInt16(0x7fc0 + ($0 & 63)) }
                let nanNorm = trial.normType == .bfloat16
                    ? MLXArray(payloads, [256]).view(dtype: .bfloat16)
                    : MLXArray(payloads.map { UInt32($0) << 16 }, [256]).view(dtype: .float32)
                try fault.check()
                let (x, offset) = probes[1]
                guard let got = trial.project(sample[1], x, offset, probeNorm: nanNorm)
                else { return nil }
                let current = try reference(sample[1], x, offset, probeNorm: nanNorm)
                guard try Qwen4ExpGDNPrefill.sameBits(got.arrays, current) else { return nil }
                try fault.check()
            }

            // Time three distinct banks. Require wins both with the graphs
            // built in advance and with graph construction included.
            func wins(over other: Window?) throws -> Bool {
                let name = "qk \(whole ? "head" : "tile") w=\(w) vs \(other == nil ? "stock" : "tile")"
                for build in [false, true] {
                    guard try Qwen4ExpKernelChoice.preferAlternative(
                        "\(name) build=\(build)", outputs: 5, timeGraphConstruction: build,
                        run: { alternative, i in
                            let (x, offset) = probes[i]
                            if let plan = alternative ? trial : other {
                                return plan.project(sample[i], x, offset)?.arrays ?? []
                            }
                            return try reference(sample[i], x, offset)
                        })
                    else { return false }
                    try fault.check()
                }
                return true
            }
            guard try wins(over: nil) else { return nil }
            if let previous, try !wins(over: previous) { return nil }
            return trial
        }
    }

    private static let kernel = MLXFast.metalKernel(
        name: "qwen4_verify_qk",
        inputNames: [
            "x", "wq", "sq", "bq", "wk", "sk", "bk", "wv", "sv", "bv",
            "wi", "si", "bi", "nq", "nk", "eps", "offs", "log_base",
        ],
        outputNames: ["yq", "yk", "yv", "yi", "gate"],
        source: source, ensureRowContiguous: true)

    // One 256-row block is one Q head, its gate, a K or V head, or the
    // short 128-row index key. Each SIMD group projects four rows at a time.
    // WHOLE keeps a complete head in the group. The alternative uses many
    // small tiles and leaves normalization to the existing second launch.
    private static let source = """
        static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                      "only scalar alignment is required");
        constexpr uint R = 4;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint start = threadgroup_position_in_grid.x * (WHOLE ? 256u : 8u);
        const uint block = start / 256u;
        const bool query = block < 32 && (block & 1u) == 0;
        const bool key = block == 32 || block == 33;
        const uint head = block < 32 ? block / 2 : block & 1u;
        const device uint* w = block < 32 ? wq : (key ? wk : (block < 36 ? wv : wi));
        const device T* s = block < 32 ? sq : (key ? sk : (block < 36 ? sv : si));
        const device T* b = block < 32 ? bq : (key ? bk : (block < 36 ? bv : bi));
        const uint base = block < 32 ? block * 256 : head * 256;
        threadgroup T projected[WHOLE ? TC * 256 : 1];
        threadgroup float sums[WHOLE ? TC * 256 : 1];
        threadgroup T rotated[WHOLE ? TC * 64 : 1];

        // Compute the very same eight-term FP32 activation sums once per
        // block. One thread handles one token, step and lane.
        if (WHOLE) {
          const uint tid = thread_index_in_threadgroup;
          if (tid < TC * 256) {
            float sum = 0.0f;
            for (int j = 0; j < 8; ++j) sum += float(x[tid * 8 + j]);
            sums[tid] = sum;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Each of the 32 lanes supplies a scale and a bias for one
        // 64-element group. All eight lanes using that group take its pair.
        const uint passes = WHOLE && block < 36 ? 2 : 1;
        _Pragma("clang loop unroll(disable)")
        for (uint pass = 0; pass < passes; ++pass) {
          const uint d = (start & 255u) + sg * R + pass * 128;
          uint factors[R];
          float result[TC][R] = {};
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < R; ++r) {
            const uint i = (base + d + r) * 32 + lane;
            factors[r] = as_type<uint>(ushort2(as_type<ushort>(s[i]), as_type<ushort>(b[i])));
          }
          for (uint step = 0; step < 8; ++step) {
            const uint col = step * 256 + lane * 8;
            half4 bytes[R][2];
            float scale[R], bias[R];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < R; ++r) {
              const uint i = (base + d + r) * 512 + col / 4;
              const uint2 p = uint2(*(const device packed_uint2*)(w + i));
              bytes[r][0] = half4(as_type<uchar4>(p.x));
              bytes[r][1] = half4(as_type<uchar4>(p.y));
              const ushort2 pair = as_type<ushort2>(simd_shuffle(factors[r], ushort(col / 64)));
              scale[r] = float(as_type<T>(pair.x));
              bias[r] = float(as_type<T>(pair.y));
            }
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              const device packed_ushort4* a = (const device packed_ushort4*)(x + t * 2048 + col);
              float sum = WHOLE ? sums[t * 256 + col / 8] : 0.0f;
              float dots[R] = {};
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < 2; ++h) {
                const float4 v = float4(as_type<vec<T, 4>>(ushort4(a[h])));
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; ++j) {
                  if (!WHOLE) sum += v[j];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < R; ++r) dots[r] += v[j] * float(bytes[r][h][j]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < R; ++r) {
                const float term = scale[r] * dots[r] + sum * bias[r];
                result[t][r] += term;
              }
            }
          }
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < R; ++r) {
              const float value = simd_sum(result[t][r]);
              if (lane != 0) continue;
              if (WHOLE && (query || key)) projected[t * 256 + d + r] = T(value);
              else if (query) yq[(t * 16 + head) * 256 + d + r] = T(value);
              else if (block < 32) gate[(t * 16 + head) * 256 + d + r] = T(value);
              else if (key) yk[t * 512 + base + d + r] = T(value);
              else if (block < 36) yv[t * 512 + base + d + r] = T(value);
              else yi[t * 128 + d + r] = T(value);
            }
          }
        }
        if (!WHOLE || !(query || key)) return;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= TC) return;

        // One SIMD group per token. Same lane partition and BF16 boundary
        // as qwen4_qsa_qk_norm_rope, including the zero-centred weight.
        const threadgroup T* row = projected + sg * 256;
        device T* out = (query ? yq : yk) + (head * TC + sg) * 256;
        float values[8];
        float total = 0.0f;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          for (int blk = 0; blk < 2; ++blk) {
            for (int i = 0; i < 4; ++i) {
              const int idx = blk * 128 + int(lane) * 4 + i;
              const float v = float(row[idx]);
              values[blk * 4 + i] = v;
              const float squared = v * v;
              total = squared + total;
            }
          }
          total = 0.0f + total;
        }
        total = simd_sum(total);
        threadgroup T* normed = rotated + sg * 64;
        {
          #pragma clang fp reassociate(off)
          #pragma clang fp contract(off)
          const float mean = total * (1.0f / float(256));
          const float shifted = mean + eps[0];
          const float inv = metal::precise::rsqrt(shifted);
          for (int blk = 0; blk < 2; ++blk) {
            for (int i = 0; i < 4; ++i) {
              const int idx = blk * 128 + int(lane) * 4 + i;
              const float n = values[blk * 4 + i] * inv;
              const float wv = float(query ? nq[idx] : nk[idx]);
              const float scale = 1.0f + wv;
              if (idx < 64) normed[idx] = T(n * scale);
              else out[idx] = T(n * scale);
            }
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Match the stock rotation's four adjacent pairs per active
        // lane, including the default contraction and BF16 casts.
        const int offset = int(offs[0]);
        const float pos_l = static_cast<float>(int(sg) + offset);
        for (int i = 0; i < 4; ++i) {
          const int d = int(lane) * 4 + i;
          if (d < 32) {
            float dd = static_cast<float>(d) / static_cast<float>(32);
            float inv_freq = metal::precise::exp2(-dd * log_base[0]);
            float L_ = 1.0f * pos_l;
            float theta = L_ * inv_freq;
            float costheta = metal::fast::cos(theta);
            float sintheta = metal::fast::sin(theta);
            float x1 = static_cast<float>(normed[d]);
            float x2 = static_cast<float>(normed[d + 32]);
            float rx1 = x1 * costheta - x2 * sintheta;
            float rx2 = x1 * sintheta + x2 * costheta;
            out[d] = static_cast<T>(rx1);
            out[d + 32] = static_cast<T>(rx2);
          }
        }
        """
}
