// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Runs a load-time comparison; a launch error counts as a difference.
func qwen4PromptLaunchMatches(_ name: String, _ compare: () throws -> Int) -> Bool {
    let differing = (try? withError { error -> Int in
        let count = try compare()
        try error.check()
        return count
    }) ?? -1
    FileHandle.standardError.write(
        Data("[\(name)] load-time self-check: \(differing < 0 ? "launch failed" : "\(differing) differ")\n".utf8))
    return differing == 0
}

/// The hyper-connection up-mix (`qwen4_hc_upmix` and its act / grouped forms)
/// with the four stream gates evaluated side by side.
///
/// A SIMD group ends with one value per stream, and lane 0 took the four
/// sigmoids in turn while the other lanes waited. Here lane s takes stream s:
/// its sigmoid, its product with the stream value it alone reads, and lane 0
/// then adds the four in the same order. The 8-bit rows load four weights at
/// a time. Same operations, same order: the same bits.
///
/// Compared with the stock kernels at load on this checkpoint's up bank, for
/// one to four tokens; a differing value or a failed launch keeps the stock
/// kernels. Kill: `DARKBLOOM_QWEN4_HC_UPMIX_LANES=0`.
enum Qwen4ExpHCUpmixLanes {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_UPMIX_LANES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    nonisolated(unsafe) static var verified = false

    private static func replacing(_ text: String, _ old: String, _ new: String) -> String? {
        text.components(separatedBy: old).count == 2
            ? text.replacingOccurrences(of: old, with: new) : nil
    }

    static let header: String? = replacing(
        upmixHeader, "for (int i = 0; i < N; ++i) accum += xt[i] * w[i];",
        """
        for (int i = 0; i < N; i += 4) {
                    const uchar4 b = as_type<uchar4>(*(const device uint*)(w + i));
                    for (int j = 0; j < 4; ++j) accum += xt[i + j] * b[j];
                }
        """)

    private static func source(_ stock: String) -> String? {
        let streams = """
                T stream_pre[4];
                for (int s = 0; s < 4; ++s) {
                    stream_pre[s] = normed[size_t(tok) * ROWS_OUT + column + s * H];
                }
                """
        let own = "const T stream_own = normed[size_t(tok) * ROWS_OUT + column + int(lane & 3u) * H];"
        guard let loaded = replacing(stock, streams, own),
            let end = loaded.range(of: "T up[4];"),
            loaded.components(separatedBy: "T up[4];").count == 2
        else { return nil }
        return loaded[..<end.lowerBound] + """
                T up[4];
                for (int s = 0; s < 4; ++s) {
                    up[s] = T(simd_sum(result[s]));
                }
                const uint own = lane & 3u;
                T gate = hcu_sigmoid(own == 0u ? up[0] : own == 1u ? up[1] : own == 2u ? up[2] : up[3]);
                T product = gate * stream_own;
                T lifted = product + T(0);
                const float l0 = simd_broadcast(float(lifted), 0);
                const float l1 = simd_broadcast(float(lifted), 1);
                const float l2 = simd_broadcast(float(lifted), 2);
                const float l3 = simd_broadcast(float(lifted), 3);
                if (lane == 0) {
                    T total = T(l0);
                    total = T(l1) + total;
                    total = T(l2) + total;
                    total = T(l3) + total;
                    T mean = total * T(0.25f);
                    mixed[size_t(tok) * H + column] = mean;
                }
                """
    }

    private static func make(act: Bool, grouped: Bool) -> MLXFast.MLXFastKernel? {
        guard enabled, let header, let stock = act ? qwen4HCUpmixActSource : upmixSource,
            let source = source(stock)
        else { return nil }
        let text =
            grouped
            ? Qwen4ExpHCHybrid.groupedSource(
                source, token: "const uint tok = threadgroup_position_in_grid.z;",
                simdgroup: "const uint sg = simdgroup_index_in_threadgroup;") : source
        return MLXFast.metalKernel(
            name: "qwen4_hc_upmix_lanes\(act ? "_act" : "")\(grouped ? "_tg" : "")",
            inputNames: ["combined", "w", "scales", "biases", "normed"] + (act ? ["act"] : []),
            outputNames: ["mixed", "injection"], source: text, header: header,
            ensureRowContiguous: true)
    }

    private static let plain = make(act: false, grouped: false)
    private static let plainGrouped = make(act: false, grouped: true)
    private static let act = make(act: true, grouped: false)
    private static let actGrouped = make(act: true, grouped: true)

    static func kernel(act wantsAct: Bool, grouped: Bool) -> MLXFast.MLXFastKernel? {
        wantsAct ? (grouped ? actGrouped : act) : (grouped ? plainGrouped : plain)
    }

    static func preCheck(_ up: Linear, hidden: Int, hcCount: Int) {
        guard enabled, hcCount == 4, let q = up as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, let biases = q.biases,
            q.scales.dtype == .bfloat16, biases.dtype == .bfloat16, q.weight.dtype == .uint32,
            q.weight.dim(0) == hcCount * hidden
        else { return }
        let rows = q.weight.dim(1) * 4
        let packs = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: rows, outputDim: hcCount * hidden, bits: q.bits)
        verified = qwen4PromptLaunchMatches("qwen4-hc-upmix-lanes") {
            var differing = 0
            for tokens in 1 ... 4 {
                func random(_ width: Int, _ seed: Int, _ scale: Float) -> MLXArray {
                    (MLXRandom.normal([1, tokens, width], key: MLXRandom.key(UInt64(seed + tokens)))
                        * scale).asType(.bfloat16)
                }
                let combined = random(rows + hcCount, 500, Float(tokens) * 2)
                let normed = random(hcCount * hidden, 600, 1)
                let activated = random(rows, 700, Float(tokens))
                for act in [false, true] {
                    for grouped in [false, true] {
                        guard let stock = Qwen4ExpHCFused.stockUpmixKernel(act: act, grouped: grouped),
                            let lanes = kernel(act: act, grouped: grouped)
                        else { return -1 }
                        func launch(_ kernel: MLXFast.MLXFastKernel) -> [MLXArray] {
                            kernel(
                                [combined, q.weight, q.scales, biases, normed]
                                    + (act ? [activated] : []),
                                template: [
                                    ("T", DType.bfloat16), ("BITS", q.bits), ("GS", q.groupSize),
                                    ("K_SIZE", rows), ("H", hidden), ("PACKS_PER_THREAD", packs),
                                ],
                                grid: grouped
                                    ? (32, 2 * tokens * (hidden / 2 + 1), 1)
                                    : (32, 2 * (hidden / 2 + 1), tokens),
                                threadGroup: grouped ? (32, 2 * tokens, 1) : (32, 2, 1),
                                outputShapes: [[1, tokens, hidden], [1, tokens, hcCount]],
                                outputDTypes: [.bfloat16, .bfloat16])
                        }
                        for (a, b) in zip(launch(stock), launch(lanes)) {
                            differing += notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                                .asType(.int32).sum().item(Int.self)
                        }
                    }
                }
            }
            return differing
        }
    }
}

/// Packs each target HC up-mix bank's 4-stream BF16 `(scale, bias)` pairs into
/// one immutable `[2048, 4, 4]` `uint32` array (`[column, group, stream]`,
/// 128 KiB per mixer = 10 MiB across 80 target mixers). Each lane loads all
/// four streams' affine factors with one 16-byte aligned `uint4` read and
/// unpacks them via `as_type<ushort2>`, keeping `Qwen4ExpHCUpmixLanes`'s
/// exact arithmetic and reduction order. Kill: `DARKBLOOM_QWEN4_HC_PACKED_FACTORS=0`.
enum Qwen4ExpHCUpmixPackedFactors {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_PACKED_FACTORS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    struct SelectionKey: Hashable {
        let tokens: Int
        let act: Bool
        let grouped: Bool
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = Set<SelectionKey>()
    nonisolated(unsafe) private static var launchCache: [SelectionKey: MLXFast.MLXFastKernel.Launch] = [:]

    static func pack(_ up: Linear, hidden: Int, hcCount: Int) -> MLXArray? {
        guard hcCount == 4, hidden == 2048, let q = up as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.bias == nil, q.mode == .affine, q.bits == 8, q.groupSize == 64,
            let biases = q.biases,
            q.scales.dtype == .bfloat16, biases.dtype == .bfloat16, q.weight.dtype == .uint32,
            q.weight.shape == [8192, 64],
            q.scales.shape == [8192, 4], biases.shape == [8192, 4]
        else { return nil }
        let s = q.scales.view(dtype: .uint16).reshaped(4, 2048, 4).transposed(1, 2, 0).asType(.uint32)
        let b = biases.view(dtype: .uint16).reshaped(4, 2048, 4).transposed(1, 2, 0).asType(.uint32)
        return contiguous(s | (b << 16))
    }

    private static func source(act: Bool) -> String {
        let loadInput = act
            ? "xb[i] = act[size_t(tok) * K_SIZE + col + i];"
            : "xb[i] = hcu_input(mix, col + i);"
        return """
            constexpr int PF = 4;
            constexpr int BP = 4;
            constexpr int PPT = 2;
            constexpr int VPT = 8;
            constexpr int ROWS_OUT = 4 * H;
            static_assert(BITS == 8 && GS == 64 && K_SIZE == 256 && H == 2048 && PACKS_PER_THREAD == 2,
                          "HC packed factors geometry");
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
            const T stream_own = normed[size_t(tok) * ROWS_OUT + column + int(lane & 3u) * H];
            const uint group = lane >> 3;
            const uint4 factors = ((const device uint4*)packed_factors)[uint(column) * 4u + group];
            const int col = int(lane) * VPT;
            T xb[VPT];
            for (int i = 0; i < VPT; ++i) {
                \(loadInput)
            }
            float xv[VPT];
            const float sum = hcu_load_vector<T, VPT, BITS>(xb, xv);
            float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const device uint8_t* wbase = (const device uint8_t*)w + int(lane) * (PPT * BP);
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < 4; ++s) {
                const int n = column + s * H;
                const ushort2 sb = as_type<ushort2>(factors[s]);
                const float scale = float(as_type<bfloat>(sb.x));
                const float bias = float(as_type<bfloat>(sb.y));
                result[s] += hcu_qdot<VPT, BITS>(wbase + n * K_SIZE, xv, scale, bias, sum);
            }
            T up[4];
            for (int s = 0; s < 4; ++s) {
                up[s] = T(simd_sum(result[s]));
            }
            const uint own = lane & 3u;
            T gate = hcu_sigmoid(own == 0u ? up[0] : own == 1u ? up[1] : own == 2u ? up[2] : up[3]);
            T product = gate * stream_own;
            T lifted = product + T(0);
            const float l0 = simd_broadcast(float(lifted), 0);
            const float l1 = simd_broadcast(float(lifted), 1);
            const float l2 = simd_broadcast(float(lifted), 2);
            const float l3 = simd_broadcast(float(lifted), 3);
            if (lane == 0) {
                T total = T(l0);
                total = T(l1) + total;
                total = T(l2) + total;
                total = T(l3) + total;
                T mean = total * T(0.25f);
                mixed[size_t(tok) * H + column] = mean;
            }
            """
    }

    private static func make(act: Bool, grouped: Bool) -> MLXFast.MLXFastKernel? {
        guard enabled, let header = Qwen4ExpHCUpmixLanes.header else { return nil }
        let base = source(act: act)
        let text =
            grouped
            ? Qwen4ExpHCHybrid.groupedSource(
                base, token: "const uint tok = threadgroup_position_in_grid.z;",
                simdgroup: "const uint sg = simdgroup_index_in_threadgroup;")
            : base
        return MLXFast.metalKernel(
            name: "qwen4_hc_upmix_lanes_pf\(act ? "_act" : "")\(grouped ? "_tg" : "")",
            inputNames: ["combined", "w", "packed_factors", "normed"] + (act ? ["act"] : []),
            outputNames: ["mixed", "injection"],
            source: text, header: header, ensureRowContiguous: true)
    }

    private static let plain = make(act: false, grouped: false)
    private static let plainGrouped = make(act: false, grouped: true)
    private static let act = make(act: true, grouped: false)
    private static let actGrouped = make(act: true, grouped: true)

    static func kernel(act wantsAct: Bool, grouped: Bool) -> MLXFast.MLXFastKernel? {
        wantsAct ? (grouped ? actGrouped : act) : (grouped ? plainGrouped : plain)
    }

    static func preparedLaunch(tokens: Int, act: Bool, grouped: Bool, probe: Bool = false)
        -> MLXFast.MLXFastKernel.Launch?
    {
        guard enabled, (1 ... 4).contains(tokens) else { return nil }
        let key = SelectionKey(tokens: tokens, act: act, grouped: grouped)
        return lock.withLock {
            guard probe || selected.contains(key) else { return nil }
            if let cached = launchCache[key] { return cached }
            guard let k = kernel(act: act, grouped: grouped) else { return nil }
            let launch = k.prepare(
                template: [
                    ("T", DType.bfloat16), ("BITS", 8), ("GS", 64),
                    ("K_SIZE", 256), ("H", 2048), ("PACKS_PER_THREAD", 2),
                ],
                grid: grouped
                    ? (32, 2 * tokens * 1025, 1)
                    : (32, 2 * 1025, tokens),
                threadGroup: grouped ? (32, 2 * tokens, 1) : (32, 2, 1),
                outputShapes: [[1, tokens, 2048], [1, tokens, 4]],
                outputDTypes: [.bfloat16, .bfloat16])
            launchCache[key] = launch
            return launch
        }
    }

    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        lock.withLock { selected.removeAll() }
        for layer in layers {
            layer.attnHyperConnection.packedUpmixFactors = nil
            layer.mlpHyperConnection.packedUpmixFactors = nil
        }
        guard enabled, Device.defaultDevice().deviceType == .gpu, !layers.isEmpty else { return }
        let pilotMixers: [Qwen4ExpGatedResidual] =
            layers.count >= 3
            ? [
                layers[0].attnHyperConnection,
                layers[layers.count / 2].attnHyperConnection,
                layers[layers.count - 1].attnHyperConnection,
            ]
            : (0 ..< 3).map { layers[$0 % layers.count].attnHyperConnection }
        var pilotBanks: [(up: QuantizedLinear, biases: MLXArray, packed: MLXArray)] = []
        for mixer in pilotMixers {
            guard let q = mixer.inputMixWeightUp as? QuantizedLinear,
                let biases = q.biases,
                let packed = pack(q, hidden: mixer.hiddenSize, hcCount: mixer.hcCount)
            else { return }
            pilotBanks.append((q, biases, packed))
        }
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(pilotBanks.map(\.packed))

        var chosen = Set<SelectionKey>()
        for tokens in 1 ... 4 {
            let groupedOptions = tokens == 1 ? [false] : [false, true]
            for act in [false, true] {
                for grouped in groupedOptions {
                    let ok = (try? withError { error -> Bool in
                        guard let stockBase = Qwen4ExpHCFused.stockUpmixKernel(
                            act: act, grouped: grouped)
                        else { return false }
                        let incumbentKernel =
                            Qwen4ExpHCUpmixLanes.verified
                            ? (Qwen4ExpHCUpmixLanes.kernel(act: act, grouped: grouped) ?? stockBase)
                            : stockBase
                        guard let candidateLaunch = preparedLaunch(
                            tokens: tokens, act: act, grouped: grouped, probe: true)
                        else { return false }
                        let incumbentLaunch = incumbentKernel.prepare(
                            template: [
                                ("T", DType.bfloat16), ("BITS", 8), ("GS", 64),
                                ("K_SIZE", 256), ("H", 2048), ("PACKS_PER_THREAD", 2),
                            ],
                            grid: grouped
                                ? (32, 2 * tokens * 1025, 1)
                                : (32, 2 * 1025, tokens),
                            threadGroup: grouped ? (32, 2 * tokens, 1) : (32, 2, 1),
                            outputShapes: [[1, tokens, 2048], [1, tokens, 4]],
                            outputDTypes: [.bfloat16, .bfloat16])
                        try error.check()

                        var incInputs = [[MLXArray]]()
                        var candInputs = [[MLXArray]]()
                        for (i, bank) in pilotBanks.enumerated() {
                            let seed = UInt64(0x5046_0000 + tokens * 64 + (act ? 16 : 0) + (grouped ? 8 : 0) + i)
                            func rnd(_ width: Int, _ off: UInt64, _ scale: Float) -> MLXArray {
                                (MLXRandom.normal([1, tokens, width], key: MLXRandom.key(seed + off))
                                    * scale).asType(.bfloat16)
                            }
                            let combined = rnd(260, 1, Float(tokens) * 2)
                            let normed = rnd(8192, 2, 1)
                            let activated = rnd(256, 3, Float(tokens))
                            let inc =
                                [combined, bank.up.weight, bank.up.scales, bank.biases, normed]
                                + (act ? [activated] : [])
                            let cand =
                                [combined, bank.up.weight, bank.packed, normed]
                                + (act ? [activated] : [])
                            incInputs.append(inc)
                            candInputs.append(cand)
                            let ref = incumbentLaunch(inc)
                            let got = candidateLaunch(cand)
                            try error.check()
                            guard ref.count == 2, got.count == 2 else { return false }
                            try checkedEval(ref + got)
                            for (a, b) in zip(ref, got) {
                                guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == .bfloat16
                                else { return false }
                                let same = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                                try error.check()
                                try checkedEval(same)
                                guard same.item(Bool.self) else { return false }
                            }
                        }
                        let faster = try Qwen4ExpKernelChoice.preferAlternative(
                            "HC upmix packed factors rows=\(tokens) act=\(act) grouped=\(grouped)",
                            outputs: 2, trials: 24, cutoff: 0.985
                        ) { alt, i in
                            let out = alt
                                ? candidateLaunch(candInputs[i])
                                : incumbentLaunch(incInputs[i])
                            try error.check()
                            return out
                        }
                        try error.check()
                        return faster
                    }) ?? false
                    if ok { chosen.insert(SelectionKey(tokens: tokens, act: act, grouped: grouped)) }
                }
            }
        }
        lock.withLock { selected = chosen }
        var packedArrays = [MLXArray]()
        if !chosen.isEmpty || Qwen4ExpHCFused.hasQuadPackedWinners {
            for layer in layers {
                for mixer in [layer.attnHyperConnection, layer.mlpHyperConnection] {
                    if let packed = pack(
                        mixer.inputMixWeightUp, hidden: mixer.hiddenSize, hcCount: mixer.hcCount)
                    {
                        mixer.packedUpmixFactors = packed
                        packedArrays.append(packed)
                    }
                }
            }
            if !packedArrays.isEmpty { eval(packedArrays) }
        }
        let message = "[qwen4-hc-packed-factors] selected=\(chosen.count) packedMixers=\(packedArrays.count)\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    /// Test helper: force-enable all packed-factor keys and pack the given mixers
    /// without waiting for timing win on slow dev GPUs.
    static func forceSelectForTesting(_ layers: [Qwen4ExpDecoderLayer]) {
        var all = Set<SelectionKey>()
        for tokens in 1 ... 4 {
            for act in [false, true] {
                for grouped in (tokens == 1 ? [false] : [false, true]) {
                    all.insert(SelectionKey(tokens: tokens, act: act, grouped: grouped))
                }
            }
        }
        lock.withLock { selected = all }
        var packedArrays = [MLXArray]()
        for layer in layers {
            for mixer in [layer.attnHyperConnection, layer.mlpHyperConnection] {
                if let packed = pack(
                    mixer.inputMixWeightUp, hidden: mixer.hiddenSize, hcCount: mixer.hcCount)
                {
                    mixer.packedUpmixFactors = packed
                    packedArrays.append(packed)
                }
            }
        }
        if !packedArrays.isEmpty { eval(packedArrays) }
    }
}
