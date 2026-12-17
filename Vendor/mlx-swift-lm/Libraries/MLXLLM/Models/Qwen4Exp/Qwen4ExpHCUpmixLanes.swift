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
///
/// `Qwen4ExpHCUpmixShared` is the grouped form of this kernel for two to four
/// tokens: one SIMD group of the column tile stages the 8-bit weights, and
/// every token dots those bytes. Same gate, same order.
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

    static let sharedHeader: String? = header

    /// Grouped lanes body, plus a one-writer stage of the 8-bit weight tile.
    /// Nil unless this is the 8-bit grouped form the stage was written for.
    static func sharedBody(act: Bool) -> String? {
        guard let stock = act ? qwen4HCUpmixActSource : upmixSource,
            let lanes = source(stock)
        else { return nil }
        let token = "const uint tok = threadgroup_position_in_grid.z;"
        let simdgroup = "const uint sg = simdgroup_index_in_threadgroup;"
        guard lanes.components(separatedBy: token).count == 2,
            lanes.components(separatedBy: simdgroup).count == 2
        else { return nil }
        let grouped = Qwen4ExpHCHybrid.groupedSource(lanes, token: token, simdgroup: simdgroup)
        // `upmixSource` is a multiline string whose closing indent is four
        // spaces, so these lines are flush in the Metal text.
        let setup = """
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
            """
        let staged = """
            const int in_vec_size_w = K_SIZE * BP / PF;
            const int in_vec_size_g = K_SIZE / GS;
            // One block covers K on this bank (VPT * 32 == K_SIZE). Eight
            // bytes, one scale, one bias, staged once for every token.
            if (BLOCK != K_SIZE || PPT * BP != 8) return;
            threadgroup uint wS[2][4][32][2];
            threadgroup T scS[2][4][32];
            threadgroup T bsS[2][4][32];
            const uint gid = simdgroup_index_in_threadgroup;
            if (gid < 2u && tg != uint(H / 2)) {
                const int mine = int(tg) * 2 + int(gid);
                for (int s = 0; s < 4; ++s) {
                    const int n = mine + s * H;
                    const device uint* src = (const device uint*)(
                        (const device uint8_t*)w + n * in_vec_size_w + int(lane) * 8);
                    wS[gid][s][lane][0] = src[0];
                    wS[gid][s][lane][1] = src[1];
                    const int g = int(lane) / SCALE_STEP;
                    scS[gid][s][lane] = scales[n * in_vec_size_g + g];
                    bsS[gid][s][lane] = biases[n * in_vec_size_g + g];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint wLane[4][2];
            T scLane[4];
            T bsLane[4];
            if (tg != uint(H / 2)) {
                for (int s = 0; s < 4; ++s) {
                    wLane[s][0] = wS[sg][s][lane][0];
                    wLane[s][1] = wS[sg][s][lane][1];
                    scLane[s] = scS[sg][s][lane];
                    bsLane[s] = bsS[sg][s][lane];
                }
            }
            """
        guard grouped.components(separatedBy: setup).count == 2 else { return nil }
        let swapped = grouped.replacingOccurrences(of: setup, with: staged)
        // Built, not a multiline literal: the closing indent of a literal
        // was stripping the four spaces `upmixSource` keeps on these lines.
        let advance = [
            "        result[s] += hcu_qdot<VPT, BITS>(",
            "            ws[s], xv, float(sc[s][0]), float(bs[s][0]), sum);",
            "        ws[s] += BLOCK * BP / PF;",
            "        sc[s] += BLOCK / GS;",
            "        bs[s] += BLOCK / GS;",
        ].joined(separator: "\n")
        let once = [
            "        {",
            "            float accum = 0.0f;",
            "            for (int i = 0; i < VPT; i += 4) {",
            "                const uint word = wLane[s][i / 4];",
            "                const uchar4 b = as_type<uchar4>(word);",
            "                for (int j = 0; j < 4; ++j) accum += xv[i + j] * b[j];",
            "            }",
            "            result[s] += float(scLane[s]) * accum + sum * float(bsLane[s]);",
            "        }",
        ].joined(separator: "\n")
        guard swapped.components(separatedBy: advance).count == 2 else { return nil }
        let dotted = swapped.replacingOccurrences(of: advance, with: once)
        // The remainder call sits one brace deeper than the full-block call.
        let tail = [
            "            result[s] += hcu_qdot<VPT, BITS>(",
            "                ws[s], xv, float(sc[s][0]), float(bs[s][0]), sum);",
        ].joined(separator: "\n")
        guard dotted.components(separatedBy: tail).count == 2 else { return nil }
        let remainder = once.components(separatedBy: "\n").map { "    " + $0 }.joined(separator: "\n")
        let cleared = dotted.replacingOccurrences(of: tail, with: remainder)
        guard !cleared.contains("hcu_qdot"), !cleared.contains("ws[s]"),
            !cleared.contains("sc[s]"), !cleared.contains("bs[s]"),
            cleared.components(separatedBy: "wLane[s][i / 4]").count == 3,
            cleared.components(separatedBy: "for (int s = 0; s < 4; ++s) {\n        {").count == 2,
            cleared.components(separatedBy: "for (int s = 0; s < 4; ++s) {\n            {").count == 2
        else { return nil }
        return cleared
    }

    private static let header: String? = replacing(
        upmixHeader, "for (int i = 0; i < N; ++i) accum += xt[i] * w[i];",
        """
        for (int i = 0; i < N; i += 4) {
                    const uchar4 b = as_type<uchar4>(*(const device uint*)(w + i));
                    for (int j = 0; j < 4; ++j) accum += xt[i + j] * b[j];
                }
        """).map { Qwen4ExpLaneSums.on("upmix") ? $0 + Qwen4ExpLaneSums.header : $0 }

    /// Lane s's stream gate: four sums, then a pick by lane.
    private static let stockGate = """
        T up[4];
                for (int s = 0; s < 4; ++s) {
                    up[s] = T(simd_sum(result[s]));
                }
                const uint own = lane & 3u;
                T gate = hcu_sigmoid(own == 0u ? up[0] : own == 1u ? up[1] : own == 2u ? up[2] : up[3]);
        """
    /// The same gate from `qwen4_lane_sum` (`Qwen4ExpLaneSums`): lane l
    /// receives `simd_sum(result[l & 3])` directly.
    private static let laneSumGate = """
        T gate = hcu_sigmoid(T(qwen4_lane_sum<4>(result, lane)));
        """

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
                \(Qwen4ExpLaneSums.on("upmix") ? laneSumGate : stockGate)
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
        if verified {
            Qwen4ExpHCUpmixShared.preCheck(up, hidden: hidden, hcCount: hcCount, packs: packs)
        }
    }
}

/// Grouped lanes up-mix with the column tile's 8-bit weights staged once.
///
/// The grouped launch already puts every token of one column pair in one
/// threadgroup. Each token's SIMD group was reloading that column's weight
/// bytes. Here `simdgroup_index_in_threadgroup < 2` writes the two columns
/// (four streams, eight bytes a lane, one scale and one bias) and the other
/// tokens read them. The dot is the lanes `uchar4` loop. The gate is the
/// lanes gate, including `qwen4_lane_sum` when that use is on. The injection
/// tail is unchanged: token `t` still owns `tg == H/2`, `sg == 0`.
///
/// Installed only for a width whose outputs match the lanes launch on three
/// probes, uint16, and whose `preferAlternative` median is under 0.98.
/// `DARKBLOOM_QWEN4_HC_UPMIX_SHARED=0` (also `false` / `no` / `off`) keeps
/// the lanes launch. A GPU-less load never times, so the path stays off.
/// Quad up-mix, where it won, is left in place: this launch is the fallback
/// `apply` uses when `quadUpmixLaunch` is nil.
enum Qwen4ExpHCUpmixShared {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_UPMIX_SHARED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    /// `key(tokens, act)` once a width beat the lanes launch.
    nonisolated(unsafe) private static var won: Set<Int> = []
    private static let lock = NSLock()

    static func applies(tokens: Int, act: Bool) -> Bool {
        guard enabled, (2 ... 4).contains(tokens) else { return false }
        return lock.withLock { won.contains(tokens * 2 + (act ? 1 : 0)) }
    }

    /// Eight weight bytes, one bf16 scale, one bf16 bias, per lane, per
    /// stream, per column. At H=2048 that is 2,048 + 32 = 2,080 bytes.
    private static let stageBytes = 2 * 4 * 32 * (8 + 2 + 2)

    private static func kernel(act: Bool) -> MLXFast.MLXFastKernel? {
        guard enabled, let header = Qwen4ExpHCUpmixLanes.sharedHeader,
            let body = Qwen4ExpHCUpmixLanes.sharedBody(act: act)
        else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_hc_upmix_shared\(act ? "_act" : "")",
            inputNames: ["combined", "w", "scales", "biases", "normed"] + (act ? ["act"] : []),
            outputNames: ["mixed", "injection"],
            source: body, header: header, ensureRowContiguous: true)
    }

    private static let plain = kernel(act: false)
    private static let activated = kernel(act: true)

    static func launch(
        tokens: Int, act: Bool, hidden: Int, rows: Int, bits: Int, groupSize: Int, packs: Int,
        dtype: DType
    ) -> MLXFast.MLXFastKernel.Launch? {
        guard applies(tokens: tokens, act: act),
            let kernel = act ? activated : plain
        else { return nil }
        return kernel.prepare(
            template: [
                ("T", dtype), ("BITS", bits), ("GS", groupSize), ("K_SIZE", rows),
                ("H", hidden), ("PACKS_PER_THREAD", packs), ("TOKENS", tokens),
            ],
            grid: (32, 2 * tokens * (hidden / 2 + 1), 1),
            threadGroup: (32, 2 * tokens, 1),
            outputShapes: [[1, tokens, hidden], [1, tokens, 4]],
            outputDTypes: [dtype, dtype])
    }

    static func preCheck(_ up: Linear, hidden: Int, hcCount: Int, packs: Int) {
        guard enabled, Device.defaultDevice().deviceType == .gpu,
            hcCount == 4, hidden == 2048, packs == 2,
            let q = up as? QuantizedLinear, q.bits == 8, q.groupSize == 64,
            let biases = q.biases, stageBytes <= 16 * 1024
        else { return }
        let rows = q.weight.dim(1) * 4
        guard rows == 256 else { return }
        for tokens in 2 ... 4 {
            for act in [false, true] {
                guard let lanes = Qwen4ExpHCUpmixLanes.kernel(act: act, grouped: true),
                    let shared = act ? activated : plain
                else { continue }
                let matched = qwen4PromptLaunchMatches(
                    "qwen4-hc-upmix-shared rows=\(tokens) act=\(act ? 1 : 0)") {
                    var differing = 0
                    for probe in 0 ..< 3 {
                        func random(_ width: Int, _ seed: Int) -> MLXArray {
                            MLXRandom.normal(
                                [1, tokens, width],
                                key: MLXRandom.key(UInt64(8100 + tokens * 32 + probe * 8 + seed))
                            ).asType(.bfloat16)
                        }
                        let combined = random(rows + hcCount, 1)
                        let normed = random(hcCount * hidden, 2)
                        let activatedIn = random(rows, 3)
                        let inputs = [combined, q.weight, q.scales, biases, normed]
                            + (act ? [activatedIn] : [])
                        let template: [(String, any KernelTemplateArg)] = [
                            ("T", DType.bfloat16), ("BITS", q.bits), ("GS", q.groupSize),
                            ("K_SIZE", rows), ("H", hidden), ("PACKS_PER_THREAD", packs),
                        ]
                        let grid = (32, 2 * tokens * (hidden / 2 + 1), 1)
                        let threadGroup = (32, 2 * tokens, 1)
                        let shapes: [[Int]] = [[1, tokens, hidden], [1, tokens, hcCount]]
                        let types: [DType] = [.bfloat16, .bfloat16]
                        let reference = lanes(
                            inputs, template: template, grid: grid, threadGroup: threadGroup,
                            outputShapes: shapes, outputDTypes: types)
                        let candidate = shared(
                            inputs,
                            template: template + [("TOKENS", tokens)],
                            grid: grid, threadGroup: threadGroup,
                            outputShapes: shapes, outputDTypes: types)
                        guard reference.count == 2, candidate.count == 2 else { return -1 }
                        for (a, b) in zip(reference, candidate) {
                            differing += notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                                .asType(.int32).sum().item(Int.self)
                        }
                    }
                    return differing
                }
                guard matched else { continue }
                let label = "HC upmix shared weights rows=\(tokens) act=\(act ? 1 : 0)"
                let faster = (try? Qwen4ExpKernelChoice.preferAlternative(
                    label, outputs: 2
                ) { alternative, probe in
                    func random(_ width: Int, _ seed: Int) -> MLXArray {
                        MLXRandom.normal(
                            [1, tokens, width],
                            key: MLXRandom.key(UInt64(8200 + tokens * 32 + probe * 8 + seed))
                        ).asType(.bfloat16)
                    }
                    let inputs = [
                        random(rows + hcCount, 1), q.weight, q.scales, biases,
                        random(hcCount * hidden, 2),
                    ] + (act ? [random(rows, 3)] : [])
                    let kernel: MLXFast.MLXFastKernel = alternative ? shared : lanes
                    let template: [(String, any KernelTemplateArg)] = [
                        ("T", DType.bfloat16), ("BITS", q.bits), ("GS", q.groupSize),
                        ("K_SIZE", rows), ("H", hidden), ("PACKS_PER_THREAD", packs),
                    ] + (alternative ? [("TOKENS", tokens)] : [])
                    return kernel(
                        inputs, template: template,
                        grid: (32, 2 * tokens * (hidden / 2 + 1), 1),
                        threadGroup: (32, 2 * tokens, 1),
                        outputShapes: [[1, tokens, hidden], [1, tokens, hcCount]],
                        outputDTypes: [.bfloat16, .bfloat16])
                }) ?? false
                if faster {
                    lock.withLock { won.insert(tokens * 2 + (act ? 1 : 0)) }
                }
            }
        }
    }
}
