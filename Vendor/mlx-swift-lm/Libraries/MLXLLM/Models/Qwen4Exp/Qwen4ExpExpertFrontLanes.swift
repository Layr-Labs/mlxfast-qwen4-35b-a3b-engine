// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon

/// The selected front (`qwen4_moe_front_rows` / `qwen4_moe_front_routed_rows`,
/// split layout) with its SwiGLU taken over four lanes.
///
/// A threadgroup makes four products `silu(gate) * up`. One SIMD group reduced
/// its up rows, the other then reduced its gate rows behind the barrier, and
/// lane 0 took the four sigmoids in turn while 63 threads waited. Nothing in
/// the gate half depends on the up half. Here both groups reduce before the
/// barrier and lane r takes row r: its sigmoid, its product and its store.
/// The row loops, reductions, BF16 roundings and the order `(g * s) * u` are
/// the front's own (`Qwen4ExpAffineQMV`, whose sources are repeated below for
/// its 8-bit shared and 4-bit routed banks); so are the routing and the shared
/// gate logit.
///
/// All five outputs are compared bit for bit with the folded front at load
/// (`Qwen4ExpExpertFront.prepare`); a difference or a failed launch keeps the
/// front chosen there. Kill: `DARKBLOOM_QWEN4_EXPERT_FRONT_LANES=0`.
extension Qwen4ExpExpertFront {
    static let lanesEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_EXPERT_FRONT_LANES")
    static let laneSumsEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_EXPERT_FRONT_LANE_SUMS")
    static let lanePrepXEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_EXPERT_FRONT_PREP_X")

    enum ActivationPrep {
        case none, sums, prepared
    }

    /// `routeOnce`: the ids come from their own launch (the separate front);
    /// else every routed threadgroup recomputes them (the folded front).
    func laneProducts(
        _ x: MLXArray, routeOnce: Bool, activationPrep: ActivationPrep = .none,
        packedScales: Bool = false
    ) -> Output? {
        func valid(_ bank: Packed, _ shape: [Int]) -> Bool {
            bank.weight.dtype == .uint32 && bank.scales.dtype == .bfloat16
                && bank.biases.dtype == .bfloat16 && bank.scales.shape == shape
                && bank.biases.shape == shape
        }
        guard Self.lanesEnabled, Qwen4ExpAffineQMV.isEnabled(), x.ndim == 3,
            (2 ... 4).contains(x.dim(1)), valid(gate, [512, 16]), valid(up, [512, 16]),
            valid(gateLogit, [1, 32]), valid(routed, [256, 1024, 32])
        else { return nil }
        let rows = x.dim(1)
        guard routeOnce else {
            let out = Self.lanes(
                x, gate, up, gateLogit, routed, select: logits.reshaped(rows, 256), routes: true,
                activationPrep: activationPrep, packedScales: packedScales)
            return out.count == 5 ? (out[0], out[1], out[2], out[3], out[4]) : nil
        }
        guard let route = Qwen4ExpRouteOnce.apply(logits), route.ids.shape == [rows, 8],
            route.ids.dtype == .uint32
        else { return nil }
        let out = Self.lanes(
            x, gate, up, gateLogit, routed, select: route.ids, routes: false,
            activationPrep: .none)
        return out.count == 3 ? (out[0], out[1], out[2], route.ids, route.scores) : nil
    }

    /// Row tiles a slot runs before the next slot takes over. The tokens of a
    /// window share experts (28 % of the routed reads of three tokens, 31 % of
    /// four), usually at different ranks. Slot by slot (128, the front's own
    /// order) the second read of a shared expert came up to eight experts,
    /// 9 MB a token, after the first. In bands of four tiles the readers of one
    /// expert run beside each other and share its cache lines. With the eight
    /// rows of two windows four tiles beat eight; two and one add nothing. Only the order
    /// of the threadgroups changes; each computes what it did.
    /// `DARKBLOOM_QWEN4_EXPERT_FRONT_BAND=128` restores the slot order.
    static let band: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXPERT_FRONT_BAND"].flatMap { Int($0) }
        return raw.flatMap { [1, 2, 4, 8, 16, 32, 64, 128].contains($0) ? $0 : nil } ?? 4
    }()

    /// In bands the folded lanes form is the fastest at every width in the whole
    /// model (the separate routing launch costs more than it saves), so the
    /// load-time timing of the older fronts does not decide the form.
    /// `DARKBLOOM_QWEN4_EXPERT_FRONT_BAND_FOLDED=0` lets it decide.
    static let bandFolded =
        band < 128 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_EXPERT_FRONT_BAND_FOLDED")

    /// The folded form with one SIMD group a threadgroup. It takes two gate rows
    /// and the same two up rows of one expert, where a pair of groups took four
    /// rows of each and met at a barrier. Both projections read the same input,
    /// so a block's input is unpacked once for all four rows; the group holds
    /// gate and up of its rows and needs no exchange. Every row keeps its block
    /// order, its sum and its roundings. Kill:
    /// `DARKBLOOM_QWEN4_EXPERT_FRONT_ONE_GROUP=0`.
    static let oneGroup = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_EXPERT_FRONT_ONE_GROUP")

    /// Reads-first vectorized `packed_uint2` weight loads, `packed_ushort4`
    /// activation loads and `half4` 8-bit decode in `pair_rows` (both single-
    /// and paired-window one-group fronts). Bit-checked against the stock
    /// folded front at load. Kill: `DARKBLOOM_QWEN4_FRONT_VEC=0`.
    static let frontVecEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_FRONT_VEC")

    /// Four gate/up rows per SIMD group for single-window decode (rows 2..4),
    /// halving redundant `scalarLaneRoute` runs and `x` loads; bit-checked and
    /// raced per width at load. Kill: `DARKBLOOM_QWEN4_ONE_GROUP_R4=0`.
    static let oneGroupR4Enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_ONE_GROUP_R4")
    private static let oneGroupR4Lock = NSLock()
    nonisolated(unsafe) private static var oneGroupR4Widths = Set<Int>()

    /// Deduplicated 8-row paired front: one 256-thread route+compact launch
    /// (zero redundant `scalarLaneRoute` in routed tiles, ascending expert
    /// order), 8x shared-expert gate+up reuse (1x DRAM read), 8x shared
    /// gate-logit reuse, and unique-expert routed reuse up to 4 active tokens
    /// per pass (4 SGs/TG, 0 B register spill on `applegpu_g17s`). Bit-checked
    /// and raced on realistic overlapping routes at load.
    /// `DARKBLOOM_QWEN4_MTP_PAIR_DEDUP_FRONT=0` disables; `=force` skips race.
    static let pairDedupMode: (enabled: Bool, force: Bool) = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_DEDUP_FRONT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" { return (true, true) }
        return (!["0", "false", "off", "no"].contains(raw ?? ""), false)
    }()
    static var pairDedupEnabled: Bool { pairDedupMode.enabled }

    /// Deduplicated single-window 4-row front (drafted rounds): one 128-thread
    /// route+compact launch (4 SGs, ascending expert order, zero redundant
    /// `scalarLaneRoute` in routed tiles), 4x shared-expert gate+up reuse,
    /// 4x shared gate-logit reuse, and unique-expert routed reuse across all
    /// active tokens. Bit-checked and raced on chained layers with realistic
    /// 22/32 overlapping routes at load.
    /// `DARKBLOOM_QWEN4_SINGLE_DEDUP_FRONT=0` disables; `=force` skips race.
    private static let singleDedupMode: (enabled: Bool, force: Bool) = {
        let raw: String? = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_SINGLE_DEDUP_FRONT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if raw == "force" { return (true, true) }
        return (!["0", "false", "off", "no"].contains(raw ?? ""), false)
    }()
    private static var singleDedupEnabled: Bool { singleDedupMode.enabled }
    private static let singleDedupLock = NSLock()
    nonisolated(unsafe) private static var singleDedupSelected:
        (
            stream: StreamOrDevice,
            route: MLXFast.MLXFastKernel.Launch,
            front: MLXFast.MLXFastKernel.Launch
        )?

    /// `select`: the ids `[rows, 8]`, or the router logits `[rows, 256]`.
    private static func lanes(
        _ x: MLXArray, _ gate: Packed, _ up: Packed, _ gateLogit: Packed, _ routed: Packed,
        select: MLXArray, routes: Bool, activationPrep: ActivationPrep = .none,
        packedScales: Bool = false, forceR4: Bool? = nil
    ) -> [MLXArray] {
        let rows = x.dim(1)
        let joined: Bool = routes && oneGroup
        if rows == 4, joined, !packedScales, activationPrep == .none, forceR4 == nil,
            !smallShapes.contains(4), x.shape == [1, 4, 2048], x.dtype == .bfloat16,
            select.shape == [4, 256], select.dtype == .bfloat16,
            gate.bits == 8, gate.groupSize == 128, up.bits == 8, up.groupSize == 128,
            gateLogit.bits == 8, gateLogit.groupSize == 64,
            routed.bits == 4, routed.groupSize == 64,
            let dedup = singleDedupLock.withLock({ singleDedupSelected }),
            dedup.stream == .default
        {
            let out: [MLXArray] = runSingleDedup(
                x, gate, up, gateLogit, routed, logits: select,
                routeLaunch: dedup.route, frontLaunch: dedup.front)
            if out.count == 5 { return out }
        }
        var inputs: [MLXArray] = [
            x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
            gateLogit.weight, gateLogit.scales, gateLogit.biases,
            routed.weight, routed.scales, routed.biases, select,
        ]
        // The routed scales and biases from the packed copy (research5/packed-scales.md).
        var packedKernel: MLXFast.MLXFastKernel?
        if packedScales {
            guard joined, activationPrep == .none,
                let bank = Qwen4ExpPackedScales.bank(for: routed.weight),
                let found = packedOneGroupKernel
            else { return [] }
            inputs = [
                x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
                gateLogit.weight, gateLogit.scales, gateLogit.biases,
                routed.weight, bank.p, bank.nibbles, bank.table, bank.params, select,
            ]
            packedKernel = found
        }
        // Typed steps: as one expression this is too much for the type checker.
        let kernel: MLXFast.MLXFastKernel
        // An opt-in shape for two or three rows (`Qwen4ExpSmallRows`). Where the packed
        // scales apply they win.
        var small: (kernel: MLXFast.MLXFastKernel, rows: Int, groups: Int)?
        if packedKernel == nil, joined, activationPrep == .none, smallShapes.contains(rows),
            let shape = Qwen4ExpSmallRows.frontShape(rows: rows), let found = smallKernels[rows]
        {
            small = (found, shape.rows, shape.groups)
        }
        var useR4 = false
        if let packedKernel {
            kernel = packedKernel
        } else if let small {
            kernel = small.kernel
        } else if joined, activationPrep == .sums {
            let sums = laneSumsKernel(
                [x], template: [("T", DType.bfloat16)],
                grid: (32, 4, rows), threadGroup: (32, 4, 1),
                outputShapes: [[rows, 4, 32]], outputDTypes: [.float32])[0]
            inputs.append(sums)
            kernel = oneGroupSumsKernel
        } else if joined, activationPrep == .prepared {
            let prepped = lanePrepXKernel(
                [x], template: [("T", DType.bfloat16)],
                grid: (32, 4, rows), threadGroup: (32, 4, 1),
                outputShapes: [[rows, 4, 32], [rows, 4, 32, 16]],
                outputDTypes: [.float32, .float32])
            inputs.append(prepped[0])
            inputs.append(prepped[1])
            kernel = oneGroupPrepXKernel
        } else if joined,
            forceR4 ?? (oneGroupR4Enabled && oneGroupR4Lock.withLock { oneGroupR4Widths.contains(rows) }),
            let r4 = oneGroupR4Kernel
        {
            useR4 = true
            kernel = r4
        } else if joined {
            kernel = oneGroupKernel
        } else if routes, activationPrep == .sums {
            let sums = laneSumsKernel(
                [x], template: [("T", DType.bfloat16)],
                grid: (32, 4, rows), threadGroup: (32, 4, 1),
                outputShapes: [[rows, 4, 32]], outputDTypes: [.float32])[0]
            inputs.append(sums)
            kernel = routingLanesSumsKernel
        } else if routes, activationPrep == .prepared {
            let prepped = lanePrepXKernel(
                [x], template: [("T", DType.bfloat16)],
                grid: (32, 4, rows), threadGroup: (32, 4, 1),
                outputShapes: [[rows, 4, 32], [rows, 4, 32, 16]],
                outputDTypes: [.float32, .float32])
            inputs.append(prepped[0])
            inputs.append(prepped[1])
            kernel = routingLanesPrepXKernel
        } else if routes {
            kernel = routingLanesKernel
        } else {
            kernel = indexedLanesKernel
        }
        // Tiles of 2 rows by one SIMD group, or of 4 rows by one/two.
        let tiles: Int = small.map { 512 / $0.rows } ?? (useR4 ? 128 : (joined ? 256 : 128))
        let groups: Int = joined ? 1 : 2
        let together: Int = small?.groups ?? groups
        let depth: Int = tiles + 1 + 8 * tiles
        let packs: Int = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 512, bits: 8)
        let logitPacks: Int = Qwen4ExpAffineQMV.packsPerThread(
            inputDim: 2048, outputDim: 1, bits: 8)
        var shapes: [[Int]] = [[1, rows, 512], [1, rows, 1], [rows * 8, 512]]
        var types: [DType] = [.bfloat16, .bfloat16, .bfloat16]
        if routes {
            shapes.append([rows, 8])
            shapes.append([rows, 8])
            types.append(.uint32)
            types.append(.bfloat16)
        }
        return kernel(
            inputs,
            template: [
                ("T", DType.bfloat16), ("BAND", band), ("PPT", packs), ("PPT2", logitPacks),
            ],
            grid: (32, groups * rows, depth), threadGroup: (32, together, 1),
            outputShapes: shapes, outputDTypes: types)
    }

    /// The joint front routes with `scalarLaneRoute` (gunjoh001 `27e16b69`), as
    /// the one-group front of single windows does. The bit comparison at load
    /// decides as before. `DARKBLOOM_QWEN4_PAIR_SCALAR_ROUTE=0` keeps
    /// `lanesRouteSource`.
    private static let pairScalarRoute =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PAIR_SCALAR_ROUTE")

    /// Gate rows and up rows one SIMD group of the paired front takes. Four
    /// halve the threadgroups, and each ranks the experts once for its rows.
    /// `DARKBLOOM_QWEN4_MTP_PAIR_FRONT_ROWS=2` restores two.
    private static let pairFrontRows: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_FRONT_ROWS"]
        return raw.flatMap { Int($0) } == 2 ? 2 : 4
    }()
    /// `band` of the paired front, in fours of rows.
    /// `DARKBLOOM_QWEN4_MTP_PAIR_FRONT_BAND`.
    private static let pairBand: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_FRONT_BAND"]
        return raw.flatMap { Int($0) }.flatMap { [1, 2, 4, 8].contains($0) ? $0 : nil } ?? 1
    }()

    /// The one-group front over two windows of four rows: eight rows side by
    /// side in the same bands, so that the readers of one expert run beside
    /// each other across both windows. Only the row's input and logits pointers
    /// know the two windows. Inputs `x, x2`, the banks, `logits, logits2`;
    /// outputs as `lanes` gives them for eight rows.
    /// `packed`: the routed bank is read from the packed copy
    /// (`DARKBLOOM_QWEN4_PACKED_SCALES_JOINT`); its inputs then are `p_r, n_r, t_r, q_r`
    /// in place of `s_r, b_r`.
    static func pairedWindowsLaunch(packed: Bool = false, routeFirst: Bool = false)
        -> MLXFast.MLXFastKernel.Launch?
    {
        let row = "const device T* x_row = x + int(b_idx) * K_SIZE;"
        let select = "const device T* in = logits + size_t(b_idx) * 256;"
        let baseSrc = oneGroupKernelSpec.source
        let routeSource = pairScalarRoute ? scalarLaneRoute : lanesRouteSource
        guard lanesEnabled, bandFolded, oneGroup,
            baseSrc.components(separatedBy: row).count == 2,
            routeSource.components(separatedBy: select).count == 2
        else { return nil }
        // `routeFirst`: the expert ids come from `pairedRouteLaunch` (input `ids`, [8, 8]),
        // not from a route in every routed group.
        let route =
            routeFirst
            ? "const uint expert = ids[slot];"
            : routeSource.replacingOccurrences(
                of: select,
                with: "const device T* in = (b_idx < 4u ? logits : logits2) + size_t(b_idx % 4u) * 256;")
        var text = baseSrc
            .replacingOccurrences(
                of: row, with: "const device T* x_row = (b_idx < 4u ? x : x2) + int(b_idx % 4u) * K_SIZE;")
            .replacingOccurrences(of: "/*EXPERT*/", with: route)
        var routedNames = Array(lanesInputs.dropFirst())
        if packed {
            guard let rewritten = packedRoutedSource(text) else { return nil }
            text = rewritten
            routedNames = Array(routedNames.dropLast(3)) + ["w_r", "p_r", "n_r", "t_r", "q_r"]
        }
        text = text.replacingOccurrences(of: "/*ROUTED_PAIR*/", with: stockRoutedPairSource)
        guard !text.contains("/*") else { return nil }
        let tall = pairFrontRows == 4
        let text4 = text
            .replacingOccurrences(of: "constexpr int QR = 2;", with: "constexpr int QR = 4;")
            .replacingOccurrences(
                of: "float v4[4] = {gate[0], gate[1], up[0], up[1]};",
                with: "float v4[8] = {gate[0], gate[1], gate[2], gate[3], up[0], up[1], up[2], up[3]};")
            .replacingOccurrences(of: "qwen4_lane_sum<4>(v4, lane)", with: "qwen4_lane_sum<8>(v4, lane)")
            .replacingOccurrences(
                of: "simd_shuffle_down(s4, ushort(2))", with: "simd_shuffle_down(s4, ushort(4))")
        let tiles = tall ? 128 : 256
        let names = ["x", "x2"] + routedNames + (routeFirst ? ["ids"] : ["logits", "logits2"])
        let kernel = MLXFast.metalKernel(
            name: (tall ? "qwen4_moe_front_paired_windows_r4" : "qwen4_moe_front_paired_windows")
                + (packed ? "_sb20" : "") + (routeFirst ? "_rf" : ""),
            inputNames: names,
            outputNames: routeFirst ? ["y", "yl", "yr"] : ["y", "yl", "yr", "ids_out", "scores_out"],
            source: tall ? text4 : text,
            header: packed ? packedHeader : oneGroupKernelSpec.header, ensureRowContiguous: true)
        let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 512, bits: 8)
        let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("BAND", pairBand), ("PPT", packs), ("PPT2", logitPacks)],
            grid: (32, 8, tiles + 1 + 8 * tiles), threadGroup: (32, 1, 1),
            outputShapes: routeFirst
                ? [[1, 8, 512], [1, 8, 1], [64, 512]]
                : [[1, 8, 512], [1, 8, 1], [64, 512], [8, 8], [8, 8]],
            outputDTypes: routeFirst
                ? [.bfloat16, .bfloat16, .bfloat16]
                : [.bfloat16, .bfloat16, .bfloat16, .uint32, .bfloat16])
    }

    /// `DARKBLOOM_QWEN4_MTP_PAIR_SPLIT_ROUTE=1` (off by default): route the eight rows once.
    /// The paired front routes in every routed group (8,192 times a layer);
    /// here an eight-group launch writes `ids` and `scores` first (dadon,
    /// `b5d5f805` / `fd95e5a5`; M1 Max only, not judged), and the front reads
    /// `ids[slot]`. Bit-checked and timed at load; the fused front stays
    /// where it is not faster.
    static let pairSplitRouteEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_PAIR_SPLIT_ROUTE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }()

    /// The route launch of the split form: inputs `logits, logits2` ([4, 256]
    /// each), outputs `ids_out` [8, 8] (uint32) and `scores_out` [8, 8]: what
    /// `scalarLaneRoute` writes in the fused front, once per row.
    static func pairedRouteLaunch() -> MLXFast.MLXFastKernel.Launch? {
        let select = "const device T* in = logits + size_t(b_idx) * 256;"
        guard pairScalarRoute, scalarLaneRoute.components(separatedBy: select).count == 2
        else { return nil }
        let route = scalarLaneRoute.replacingOccurrences(
            of: select,
            with: "const device T* in = (b_idx < 4u ? logits : logits2) + size_t(b_idx % 4u) * 256;")
        let source = """
            constexpr bool EARLY_RANKS = true;
            const uint b_idx = threadgroup_position_in_grid.y;
            const uint sg = 0;
            const uint lane = thread_index_in_simdgroup;
            const int t = 0;
            const int k = 0;
            \(route)
            (void)expert;
            """
        guard !source.contains("/*") else { return nil }
        let kernel = MLXFast.metalKernel(
            name: "qwen4_moe_front_paired_route_only", inputNames: ["logits", "logits2"],
            outputNames: ["ids_out", "scores_out"], source: source,
            header: "using namespace metal;", ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 8, 1), threadGroup: (32, 1, 1),
            outputShapes: [[8, 8], [8, 8]], outputDTypes: [.uint32, .bfloat16])
    }

    /// One-threadgroup (8 SIMD groups = 256 threads) exact softmax + top-8 +
    /// ascending-expert compaction for two 4-row windows. Outputs:
    /// `ids_out [8, 8]`, `scores_out [8, 8]`, `u_info [64]` (low 8b expert id,
    /// bits 8..15 active token mask), `u_ranks [64]` (nibble t = rank of token t),
    /// `u_count [1]` (unique expert count in 8..64).
    static func pairedDedupRouteLaunch() -> MLXFast.MLXFastKernel.Launch? {
        guard pairDedupEnabled, lanesEnabled, bandFolded, oneGroup, pairScalarRoute else {
            return nil
        }
        let kernel = MLXFast.metalKernel(
            name: "qwen4_moe_front_paired_dedup_route",
            inputNames: ["logits", "logits2"],
            outputNames: ["ids_out", "scores_out", "u_info", "u_ranks", "u_count"],
            source: pairedDedupRouteSource,
            header: "using namespace metal;\n",
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 8, 1), threadGroup: (32, 8, 1),
            outputShapes: [[8, 8], [8, 8], [64], [64], [1]],
            outputDTypes: [.uint32, .bfloat16, .uint32, .uint32, .uint32])
    }

    /// Deduplicated 8-row paired front consuming `(u_info, u_ranks, u_count)`:
    /// - 128 TGs (4 SGs/TG = 512 SGs) shared gate+up (1 row x all 8 tokens -> 1x DRAM read)
    /// - 1 TG shared gateLogit (all 8 tokens -> 1x DRAM read)
    /// - up to 64 * 128 TGs (4 SGs/TG) routed gate+up (1 row/SG, ascending unique
    ///   expert order, reusing weights across up to 4 active tokens per pass,
    ///   streaming 4-at-a-time decode with 0 B register spill on `applegpu_g17s`).
    static func pairedDedupFrontLaunch() -> MLXFast.MLXFastKernel.Launch? {
        let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 512, bits: 8)
        let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        guard pairDedupEnabled, lanesEnabled, bandFolded, oneGroup,
            Qwen4ExpLaneSums.on("front"), packs == 2, logitPacks == 1
        else { return nil }
        let names = ["x", "x2"] + Array(lanesInputs.dropFirst()) + ["u_info", "u_ranks", "u_count"]
        let header =
            lanesHeader + "\n" + pairHeader + "\n" + dedupFrontHelpers + "\n"
            + Qwen4ExpLaneSums.header
        let kernel = MLXFast.metalKernel(
            name: "qwen4_moe_front_paired_dedup",
            inputNames: names,
            outputNames: ["y", "yl", "yr"],
            source: pairedDedupFrontSource,
            header: header,
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 4, 128 + 1 + 64 * 128), threadGroup: (32, 4, 1),
            outputShapes: [[1, 8, 512], [1, 8, 1], [64, 512]],
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
    }

    /// Contraction check for the deduplicated 8-row front against two 4-row
    /// launches of the one-group front.
    static func pairedDedupContractionMatches(
        _ frontLaunch: MLXFast.MLXFastKernel.Launch, _ routeLaunch: MLXFast.MLXFastKernel.Launch
    ) throws -> Bool {
        var values = [Float](repeating: 0, count: 8 * 2048)
        var scores = [Float](repeating: 0, count: 8 * 256)
        for t in 0 ..< 8 {
            let i = t * 2048 + (t % 2) * 2
            values[i] = 1
            values[i + 1] = 0x1p-23
            for k in 0 ..< 8 { scores[t * 256 + k] = 4 + Float(k) * 0.5 }
        }
        let x = MLXArray(values).reshaped(2, 4, 2048).asType(.bfloat16)
        let logits = MLXArray(scores).reshaped(2, 4, 256).asType(.bfloat16)
        func bank(_ shape: [Int], _ pattern: MLXArray, _ bits: Int, _ gs: Int) -> Packed {
            let groups = Array(shape.dropLast()) + [2048 / gs]
            return (
                MLXArray.full(shape, values: pattern, dtype: .uint32),
                MLXArray.full(groups, values: MLXArray(Float(1.5)), dtype: .bfloat16),
                MLXArray.full(groups, values: MLXArray(Float(-1.5)), dtype: .bfloat16), bits, gs
            )
        }
        let g = bank([512, 512], MLXArray(UInt32(0x0202_0101)), 8, 128)
        let u = bank([512, 512], MLXArray(UInt32(0x0101_0202)), 8, 128)
        let l = bank([1, 512], MLXArray(UInt32(0x0101_0101)), 8, 64)
        let pattern = (0 ..< 1024).map { UInt32($0 < 512 ? 0x2211_2211 : 0x1122_1122) }
        let r = bank([8, 1024, 256], MLXArray(pattern).reshaped(1, 1024, 1), 4, 64)
        let window = { (a: MLXArray, i: Int) in contiguous(a[i ..< i + 1]) }
        var reference = [[MLXArray]]()
        for i in 0 ..< 2 {
            let select = window(logits, i).reshaped(4, 256)
            let one = lanes(window(x, i), g, u, l, r, select: select, routes: true)
            guard one.count == 5 else { return false }
            reference.append(one)
        }
        let routed = routeLaunch([window(logits, 0).reshaped(4, 256), window(logits, 1).reshaped(4, 256)])
        guard routed.count == 5 else { return false }
        var inputs = [window(x, 0), window(x, 1)]
        for q in [g, u, l, r] { inputs += [q.weight, q.scales, q.biases] }
        inputs += [routed[2], routed[3], routed[4]]
        let out = frontLaunch(inputs)
        guard out.count == 3 else { return false }
        let got = [out[0], out[1], out[2], routed[0], routed[1]]
        let axes = [1, 1, 0, 0, 0]
        let joined = axes.enumerated().map { i, axis in
            concatenated([reference[0][i], reference[1][i]], axis: axis)
        }
        return try matches(joined, got)
    }

    /// One-threadgroup (4 SIMD groups = 128 threads) exact softmax + top-8 +
    /// ascending-expert compaction for one 4-row window. Outputs:
    /// `ids_out [4, 8]`, `scores_out [4, 8]`, `u_info [32]` (low 8b expert id,
    /// bits 8..11 active token mask), `u_ranks [32]` (nibble t = rank of token t),
    /// `u_count [1]` (unique expert count in 8..32).
    private static func singleDedupRouteLaunch() -> MLXFast.MLXFastKernel.Launch? {
        guard singleDedupEnabled, lanesEnabled, bandFolded, oneGroup else { return nil }
        let kernel = MLXFast.metalKernel(
            name: "qwen4_moe_front_single_dedup_route",
            inputNames: ["logits"],
            outputNames: ["ids_out", "scores_out", "u_info", "u_ranks", "u_count"],
            source: singleDedupRouteSource,
            header: "using namespace metal;\n",
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 4, 1), threadGroup: (32, 4, 1),
            outputShapes: [[4, 8], [4, 8], [32], [32], [1]],
            outputDTypes: [.uint32, .bfloat16, .uint32, .uint32, .uint32])
    }

    /// Deduplicated 4-row single-window front consuming `(u_info, u_ranks, u_count)`:
    /// Four SIMD groups per tile, one channel each. 128 shared tiles,
    /// one gate-logit tile and 128 tiles per active expert (at most 32).
    private static func singleDedupFrontLaunch() -> MLXFast.MLXFastKernel.Launch? {
        let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 512, bits: 8)
        let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        guard singleDedupEnabled, lanesEnabled, bandFolded, oneGroup,
            Qwen4ExpLaneSums.on("front"), packs == 2, logitPacks == 1
        else { return nil }
        let names: [String] = lanesInputs + ["u_info", "u_ranks", "u_count"]
        let header: String = lanesHeader + "\n" + dedupFrontHelpers + "\n" + Qwen4ExpLaneSums.header
        let kernel = MLXFast.metalKernel(
            name: "qwen4_moe_front_single_dedup",
            inputNames: names,
            outputNames: ["y", "yl", "yr"],
            source: singleDedupFrontSource,
            header: header,
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 4, 129 + 32 * 128), threadGroup: (32, 4, 1),
            outputShapes: [[1, 4, 512], [1, 4, 1], [32, 512]],
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
    }

    private static func runSingleDedup(
        _ x: MLXArray, _ gate: Packed, _ up: Packed, _ gateLogit: Packed, _ routed: Packed,
        logits: MLXArray,
        routeLaunch: MLXFast.MLXFastKernel.Launch,
        frontLaunch: MLXFast.MLXFastKernel.Launch
    ) -> [MLXArray] {
        let picked: [MLXArray] = routeLaunch([logits])
        guard picked.count == 5 else { return [] }
        let frontInputs: [MLXArray] = [
            x, gate.weight, gate.scales, gate.biases,
            up.weight, up.scales, up.biases,
            gateLogit.weight, gateLogit.scales, gateLogit.biases,
            routed.weight, routed.scales, routed.biases,
            picked[2], picked[3], picked[4],
        ]
        let out: [MLXArray] = frontLaunch(frontInputs)
        guard out.count == 3 else { return [] }
        return [out[0], out[1], out[2], picked[0], picked[1]]
    }

    private static func singleDedupBlockOutput(
        _ front: [MLXArray], down: Packed, routedDown: Packed
    ) -> MLXArray? {
        guard front.count == 5 else { return nil }
        let output: Output = (front[0], front[1], front[2], front[3], front[4])
        let alone = Qwen4ExpExpertTail(shared: down, routed: routedDown, rows: 4)
        let y: MLXArray? =
            alone.apply(output.swiglu, front: output)
            ?? Qwen4ExpAffineQMV.tryMoETail(
                sharedX: output.swiglu, shared: down, routedX: output.routed,
                indices: output.ids, routed: routedDown, scores: output.scores,
                gate: output.gateLogit, rows: 4, topK: 8, rowsAdjacent: true)
        return y?.reshaped(1, 4, 2048)
    }

    /// Realistic 4-token route (22 unique experts out of 32 slots, ~31% overlap,
    /// exercising multiplicities 1..4 across all 256 experts) for fair load-time
    /// timing of the single-window deduplicated front.
    private static func realisticSingleOverlapLogits(layerOffset: Int) -> MLXArray {
        var scores: [Float] = [Float](repeating: 0, count: 4 * 256)
        func eid(_ idx: Int) -> Int { (idx * 37 + layerOffset * 7) & 255 }
        func set(_ tok: Int, _ slot: Int, _ idx: Int) {
            scores[tok * 256 + eid(idx)] = 8.0 - Float(slot) * 0.5 + Float(tok) * 0.01
        }
        // 1 expert x 4 tokens (4 slots)
        for t in 0 ..< 4 { set(t, 0, 0) }
        // 2 experts x 3 tokens (6 slots)
        set(0, 1, 1); set(1, 1, 1); set(2, 1, 1)
        set(0, 2, 2); set(1, 2, 2); set(3, 1, 2)
        // 3 experts x 2 tokens (6 slots)
        set(0, 3, 3); set(2, 2, 3)
        set(1, 3, 4); set(3, 2, 4)
        set(2, 3, 5); set(3, 3, 5)
        // 16 experts x 1 token (16 slots) -> 22 unique experts, 32 slots
        var next = 6
        for t in 0 ..< 4 {
            for slot in 4 ... 7 {
                set(t, slot, next)
                next += 1
            }
        }
        return MLXArray(scores).reshaped(4, 256).asType(.bfloat16)
    }

    /// Edge-case 4-row routes for bit checks: rank ties, all-zero tie,
    /// boundary experts `[0, 255, 1, 254]` shared by all 4 rows at changing
    /// ranks, and 32 completely disjoint experts (`u_count == 32`).
    private static func singleDedupSyntheticLogits() -> [MLXArray] {
        var ties: [Float] = [Float](repeating: 0, count: 4 * 256)
        ties[0] = 0.001
        let allZero = MLXArray.zeros([4, 256], dtype: .bfloat16)
        var shared: [Float] = [Float](repeating: 0, count: 4 * 256)
        let boundary: [Int] = [0, 255, 1, 254]
        for t in 0 ..< 4 {
            for slot in 0 ..< 8 {
                let expert: Int = slot < 4 ? boundary[slot] : 8 * t + slot
                shared[t * 256 + expert] = 4 + Float((slot + 3 * t) % 8) * 0.5
            }
        }
        var disjoint: [Float] = [Float](repeating: 0, count: 4 * 256)
        for t in 0 ..< 4 {
            for slot in 0 ..< 8 {
                let expert: Int = ((t * 8 + slot) * 7) & 255
                disjoint[t * 256 + expert] = 4 + Float(slot) * 0.5
            }
        }
        return [
            MLXArray(ties).reshaped(4, 256).asType(.bfloat16),
            allZero,
            MLXArray(shared).reshaped(4, 256).asType(.bfloat16),
            MLXArray(disjoint).reshaped(4, 256).asType(.bfloat16),
        ]
    }

    /// Contraction check for the deduplicated 4-row front against the stock
    /// one-group front.
    private static func singleDedupContractionMatches(
        _ routeLaunch: MLXFast.MLXFastKernel.Launch,
        _ frontLaunch: MLXFast.MLXFastKernel.Launch
    ) throws -> Bool {
        var values: [Float] = [Float](repeating: 0, count: 4 * 2048)
        var scores: [Float] = [Float](repeating: 0, count: 4 * 256)
        for t in 0 ..< 4 {
            let idx = t * 2048 + (t % 2) * 2
            values[idx] = 1
            values[idx + 1] = 0x1p-23
            for k in 0 ..< 8 { scores[t * 256 + k] = 4 + Float(k) * 0.5 }
        }
        let x: MLXArray = MLXArray(values).reshaped(1, 4, 2048).asType(.bfloat16)
        let logits: MLXArray = MLXArray(scores).reshaped(4, 256).asType(.bfloat16)
        func bank(_ shape: [Int], _ pattern: MLXArray, _ bits: Int, _ gs: Int) -> Packed {
            let groups: [Int] = Array(shape.dropLast()) + [2048 / gs]
            return (
                MLXArray.full(shape, values: pattern, dtype: .uint32),
                MLXArray.full(groups, values: MLXArray(Float(1.5)), dtype: .bfloat16),
                MLXArray.full(groups, values: MLXArray(Float(-1.5)), dtype: .bfloat16),
                bits, gs
            )
        }
        let g: Packed = bank([512, 512], MLXArray(UInt32(0x0202_0101)), 8, 128)
        let u: Packed = bank([512, 512], MLXArray(UInt32(0x0101_0202)), 8, 128)
        let l: Packed = bank([1, 512], MLXArray(UInt32(0x0101_0101)), 8, 64)
        let pattern: [UInt32] = (0 ..< 1024).map { idx -> UInt32 in
            idx < 512 ? 0x2211_2211 : 0x1122_1122
        }
        let r: Packed = bank([8, 1024, 256], MLXArray(pattern).reshaped(1, 1024, 1), 4, 64)
        let ref: [MLXArray] = lanes(x, g, u, l, r, select: logits, routes: true)
        let got: [MLXArray] = runSingleDedup(
            x, g, u, l, r, logits: logits, routeLaunch: routeLaunch, frontLaunch: frontLaunch)
        return try matches(ref, got)
    }

    private struct SingleDedupCase {
        let x: MLXArray
        let gate: Packed
        let up: Packed
        let gateLogit: Packed
        let down: Packed
        let routedGateUp: Packed
        let routedDown: Packed
        let overlap: MLXArray
    }

    /// Bit-check and race the deduplicated single-window 4-row front against
    /// the active 4-row incumbent (`QR=4` or `QR=2`), chained across 3 layers
    /// with realistic 22/32 expert overlap, before any compiled MoE trace is built.
    private static func prepareSingleDedupFront(_ layers: [Qwen4ExpDecoderLayer]) {
        singleDedupLock.withLock { singleDedupSelected = nil }
        let label: String = "single dedup front vs incumbent rows=4"
        func log(_ detail: String) {
            FileHandle.standardError.write(
                Data("[qwen4-kernel-choice] \(label) \(detail)\n".utf8))
        }
        guard singleDedupEnabled else {
            log("disabled")
            return
        }
        guard lanesEnabled, bandFolded, oneGroup, layers.count >= 3,
            Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMV.isEnabled(), Qwen4ExpFusions.isEnabled,
            Qwen4ExpRowOwnedRouter.enabled(),
            Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXACT_SHARED_GATE"] != "0",
            let routeLaunch = singleDedupRouteLaunch(),
            let frontLaunch = singleDedupFrontLaunch()
        else {
            log("unavailable kept original")
            return
        }
        typealias Folds = Qwen4ExpMoEDecodeFolds
        typealias BlockRun = ([MLXArray]) -> [MLXArray]
        let sampleLayers: [Qwen4ExpDecoderLayer] =
            layers.count == 3
            ? layers : [layers[0], layers[layers.count / 2], layers[layers.count - 1]]
        let blocks: [Qwen35SparseMoeBlock] = sampleLayers.map(\.mlp)
        var stage: String = "packing"
        var measured: Double? = nil
        let won: Bool = (try? withError { error -> Bool in
            var cases: [SingleDedupCase] = []
            cases.reserveCapacity(3)
            let scales: [Float] = [1, 4, 0.05]
            for (i, block) in blocks.enumerated() {
                stage = "packing layer=\(i)"
                guard block.numExperts == 256, block.topK == 8, block.normTopkProb,
                    let g = Folds.qmvPacking(block.sharedExpert.gateProj, rows: 4),
                    let u = Folds.qmvPacking(block.sharedExpert.upProj, rows: 4),
                    let l = Folds.qmvPacking(block.sharedExpertGate, rows: 4),
                    let d = Folds.qmvPacking(block.sharedExpert.downProj, rows: 4),
                    let banks = block.switchMLP.qwen4DecodeBanks(
                        MLXArray.zeros([4, 8], dtype: .uint32)),
                    g.bits == 8, g.groupSize == 128, g.weight.shape == [512, 512],
                    u.bits == 8, u.groupSize == 128, u.weight.shape == [512, 512],
                    l.bits == 8, l.groupSize == 64, l.weight.shape == [1, 512],
                    d.bits == 8, d.groupSize == 128, d.weight.shape == [2048, 128],
                    banks.gateUp.bits == 4, banks.gateUp.groupSize == 64,
                    banks.gateUp.weight.shape == [256, 1024, 256],
                    banks.down.bits == 4, banks.down.groupSize == 64,
                    banks.down.weight.shape == [256, 2048, 64]
                else { return false }
                let overlap: MLXArray = realisticSingleOverlapLogits(layerOffset: i)
                for (j, factor) in scales.enumerated() {
                    let seed: UInt64 = UInt64(0x5344_0000 + 8 * i + j)
                    let x: MLXArray = (MLXRandom.normal([1, 4, 2048], key: MLXRandom.key(seed)) * factor)
                        .asType(.bfloat16)
                    stage = "router layer=\(i) scale=\(j)"
                    guard let projected = Qwen4ExpRouterGEMV.apply(block.gate, x) else {
                        return false
                    }
                    let realLogits: MLXArray = projected.reshaped(4, 256)
                    if i == 0, j == 0 {
                        let probe: Self = Self(
                            gate: g, up: u, gateLogit: l, routed: banks.gateUp,
                            logits: projected.reshaped(1, 4, 256), adjacent: true)
                        let incumbent: Method = probe.method(for: x)
                        guard incumbent == .foldedLanes, !smallShapes.contains(4) else {
                            stage = "ineligible incumbent=\(incumbent.rawValue)"
                            return false
                        }
                    }
                    // Eight probes per layer: three real scales, overlap and four edge cases.
                    var routes: [MLXArray] = [realLogits]
                    if j == 0 {
                        routes.append(overlap)
                        routes.append(contentsOf: singleDedupSyntheticLogits())
                    }
                    for (index, routeLogits) in routes.enumerated() {
                        let probeID: String = "layer=\(i) scale=\(j) route=\(index)"
                        var reference: [MLXArray] = []
                        for repeatIndex in 0 ..< 3 {
                            let tag: String = "\(probeID) repeat=\(repeatIndex)"
                            stage = "incumbent \(tag)"
                            let ref: [MLXArray] = lanes(
                                x, g, u, l, banks.gateUp, select: routeLogits, routes: true)
                            try error.check()
                            guard ref.count == 5 else { return false }
                            if repeatIndex == 0 {
                                try checkedEval(ref)
                                reference = ref
                            } else {
                                guard try matches(reference, ref) else { return false }
                            }
                            stage = "candidate \(tag)"
                            let got: [MLXArray] = runSingleDedup(
                                x, g, u, l, banks.gateUp, logits: routeLogits,
                                routeLaunch: routeLaunch, frontLaunch: frontLaunch)
                            try error.check()
                            guard try matches(reference, got) else { return false }
                        }
                    }
                    if j == 0 {
                        cases.append(
                            SingleDedupCase(
                                x: x, gate: g, up: u, gateLogit: l, down: d,
                                routedGateUp: banks.gateUp, routedDown: banks.down,
                                overlap: overlap))
                    }
                }
            }
            stage = "contraction"
            guard cases.count == 3,
                try singleDedupContractionMatches(routeLaunch, frontLaunch)
            else { return false }

            // Compiled front + tail replay bit-check on both sides (2nd call replays).
            func makeRunner(_ c: SingleDedupCase, dedup: Bool) -> BlockRun {
                let run: BlockRun = { args in
                    let frontOut: [MLXArray] =
                        dedup
                        ? runSingleDedup(
                            args[0], c.gate, c.up, c.gateLogit, c.routedGateUp, logits: args[1],
                            routeLaunch: routeLaunch, frontLaunch: frontLaunch)
                        : lanes(
                            args[0], c.gate, c.up, c.gateLogit, c.routedGateUp, select: args[1],
                            routes: true)
                    guard let y = singleDedupBlockOutput(
                        frontOut, down: c.down, routedDown: c.routedDown)
                    else { return [] }
                    return [y]
                }
                return Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], run) : run
            }
            let baseRunners: [BlockRun] = cases.map { makeRunner($0, dedup: false) }
            let candRunners: [BlockRun] = cases.map { makeRunner($0, dedup: true) }
            for i in 0 ..< cases.count {
                let c = cases[i]
                for replay in 0 ..< 3 {
                    stage = "block layer=\(i) replay=\(replay)"
                    let want: [MLXArray] = baseRunners[i]([c.x, c.overlap])
                    let got: [MLXArray] = candRunners[i]([c.x, c.overlap])
                    try error.check()
                    guard want.count == 1, got.count == 1, try matches(want, got) else {
                        return false
                    }
                }
            }
            func chain(_ alternative: Bool, _ i: Int) -> [MLXArray] {
                var out: MLXArray?
                for step in 0 ..< 3 {
                    let idx: Int = (i + step) % cases.count
                    let c: SingleDedupCase = cases[idx]
                    let inp: MLXArray = out ?? c.x
                    let res: [MLXArray] = (alternative ? candRunners[idx] : baseRunners[idx])([
                        inp, c.overlap,
                    ])
                    guard res.count == 1 else { return [] }
                    out = res[0]
                }
                guard let out else { return [] }
                return [out]
            }
            for i in 0 ..< 3 {
                stage = "chain start=\(i)"
                guard try matches(chain(false, i), chain(true, i)) else { return false }
                try error.check()
            }
            if singleDedupMode.force { return true }
            stage = "timing"
            measured = try Qwen4ExpKernelChoice.balancedRatio(
                outputs: 1, timeGraphConstruction: false, pairCount: 12, run: chain)
            try error.check()
            guard let ratio = measured else { return false }
            return ratio < 0.99
        }) ?? false
        if won {
            singleDedupLock.withLock {
                singleDedupSelected = (.default, routeLaunch, frontLaunch)
            }
        }
        if let ratio = measured {
            log("upper median relative time " + String(format: "%.4f", ratio)
                + (won ? " selected" : " kept original"))
        } else if won {
            log("forced selected")
        } else {
            log("\(stage) failed kept original")
        }
    }

    /// Bit-check and race single-window `QR = 4` against `QR = 2` on widths
    /// 2..4 (Prompt 1), called at load before any compiled MoE trace is built.
    static func prepareOneGroupR4(_ layers: [Qwen4ExpDecoderLayer]) {
        oneGroupR4Lock.withLock { oneGroupR4Widths.removeAll() }
        defer { prepareSingleDedupFront(layers) }
        guard oneGroupR4Enabled, lanesEnabled, bandFolded, oneGroup, oneGroupR4Kernel != nil,
            layers.count >= 3, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMV.isEnabled()
        else { return }
        typealias Folds = Qwen4ExpMoEDecodeFolds
        let blocks = layers.map(\.mlp)
        for rows in 2 ... 4 {
            guard Qwen4ExpSmallRows.frontShape(rows: rows) == nil else { continue }
            let won: Bool = (try? withError { error -> Bool in
                var cases = [(
                    x: MLXArray, g: Packed, u: Packed, l: Packed, r: Packed,
                    logits: MLXArray, ref: [MLXArray]
                )]()
                for (i, block) in blocks.enumerated() {
                    guard block.numExperts == 256, block.topK == 8, block.normTopkProb,
                        let g = Folds.qmvPacking(block.sharedExpert.gateProj, rows: rows),
                        let u = Folds.qmvPacking(block.sharedExpert.upProj, rows: rows),
                        let l = Folds.qmvPacking(block.sharedExpertGate, rows: rows),
                        let banks = block.switchMLP.qwen4DecodeBanks(
                            MLXArray.zeros([rows, 8], dtype: .uint32)),
                        g.bits == 8, g.groupSize == 128, g.weight.shape == [512, 512],
                        u.bits == 8, u.groupSize == 128, u.weight.shape == [512, 512],
                        l.bits == 8, l.groupSize == 64, l.weight.shape == [1, 512],
                        banks.gateUp.bits == 4, banks.gateUp.groupSize == 64,
                        banks.gateUp.weight.shape == [256, 1024, 256]
                    else { return false }
                    let seed = UInt64(0x5234_0000 + rows * 16 + i)
                    let x = MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(seed))
                        .asType(.bfloat16)
                    guard let projected = Qwen4ExpRouterGEMV.apply(block.gate, x) else {
                        return false
                    }
                    let logits = projected.reshaped(rows, 256)
                    let ref = lanes(
                        x, g, u, l, banks.gateUp, select: logits, routes: true, forceR4: false)
                    let got = lanes(
                        x, g, u, l, banks.gateUp, select: logits, routes: true, forceR4: true)
                    try error.check()
                    guard try matches(ref, got) else { return false }
                    cases.append((x, g, u, l, banks.gateUp, logits, ref))
                }
                guard let first = cases.first, cases.count == 3 else { return false }
                // Tied logits + overlap + contraction bit-checks.
                var ties = [Float](repeating: 0, count: rows * 256)
                ties[0] = 0.001
                let tieLogits = MLXArray(ties).reshaped(rows, 256).asType(.bfloat16)
                guard try matches(
                    lanes(first.x, first.g, first.u, first.l, first.r, select: tieLogits, routes: true, forceR4: false),
                    lanes(first.x, first.g, first.u, first.l, first.r, select: tieLogits, routes: true, forceR4: true))
                else { return false }
                // Contraction check with R4 enabled.
                var cVals = [Float](repeating: 0, count: rows * 2048)
                var cScores = [Float](repeating: 0, count: rows * 256)
                for t in 0 ..< rows {
                    let idx = t * 2048 + (t % 2) * 2
                    cVals[idx] = 1
                    cVals[idx + 1] = 0x1p-23
                    for k in 0 ..< 8 { cScores[t * 256 + k] = 4 + Float(k) * 0.5 }
                }
                let cx = MLXArray(cVals).reshaped(1, rows, 2048).asType(.bfloat16)
                let cLogits = MLXArray(cScores).reshaped(rows, 256).asType(.bfloat16)
                func cBank(_ shape: [Int], _ pattern: MLXArray, _ bits: Int, _ gs: Int) -> Packed {
                    let groups = Array(shape.dropLast()) + [2048 / gs]
                    return (
                        MLXArray.full(shape, values: pattern, dtype: .uint32),
                        MLXArray.full(groups, values: MLXArray(Float(1.5)), dtype: .bfloat16),
                        MLXArray.full(groups, values: MLXArray(Float(-1.5)), dtype: .bfloat16),
                        bits, gs
                    )
                }
                let cg = cBank([512, 512], MLXArray(UInt32(0x0202_0101)), 8, 128)
                let cu = cBank([512, 512], MLXArray(UInt32(0x0101_0202)), 8, 128)
                let cl = cBank([1, 512], MLXArray(UInt32(0x0101_0101)), 8, 64)
                let cPat = (0 ..< 1024).map { UInt32($0 < 512 ? 0x2211_2211 : 0x1122_1122) }
                let cr = cBank([8, 1024, 256], MLXArray(cPat).reshaped(1, 1024, 1), 4, 64)
                guard try matches(
                    lanes(cx, cg, cu, cl, cr, select: cLogits, routes: true, forceR4: false),
                    lanes(cx, cg, cu, cl, cr, select: cLogits, routes: true, forceR4: true))
                else { return false }
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "expert front one-group r4 vs r2 rows=\(rows)", outputs: 5,
                    timeGraphConstruction: false, trials: 12, cutoff: 0.985
                ) { useR4, i in
                    let c = cases[i]
                    return lanes(c.x, c.g, c.u, c.l, c.r, select: c.logits, routes: true, forceR4: useR4)
                }
                try error.check()
                return faster
            }) ?? false
            if won { oneGroupR4Lock.withLock { _ = oneGroupR4Widths.insert(rows) } }
            FileHandle.standardError.write(
                Data("[qwen4-front-r4] rows=\(rows) \(won ? "selected" : "kept r2")\n".utf8))
        }
    }

    /// `contractionMatches` for these kernels: the bank where a different
    /// contraction in the row loops would change the result. Eight equal
    /// synthetic experts, so that the routing form can select them.
    static func lanesContractionMatches(
        rows: Int, routeOnce: Bool, activationPrep: ActivationPrep = .none
    ) throws -> Bool {
        var values = [Float](repeating: 0, count: rows * 2048)
        var scores = [Float](repeating: 0, count: rows * 256)
        for t in 0 ..< rows {
            let i = t * 2048 + (t % 2) * 2
            values[i] = 1
            values[i + 1] = 0x1p-23
            for k in 0 ..< 8 { scores[t * 256 + k] = 4 + Float(k) * 0.5 }
        }
        let x = MLXArray(values).reshaped(1, rows, 2048).asType(.bfloat16)
        let ids = MLXArray.zeros([rows, 8], dtype: .uint32)
        func bank(_ shape: [Int], _ pattern: MLXArray, _ bits: Int, _ gs: Int) -> Packed {
            let groups = Array(shape.dropLast()) + [2048 / gs]
            return (
                MLXArray.full(shape, values: pattern, dtype: .uint32),
                MLXArray.full(groups, values: MLXArray(Float(1.5)), dtype: .bfloat16),
                MLXArray.full(groups, values: MLXArray(Float(-1.5)), dtype: .bfloat16), bits, gs
            )
        }
        let g = bank([512, 512], MLXArray(UInt32(0x0202_0101)), 8, 128)
        let u = bank([512, 512], MLXArray(UInt32(0x0101_0202)), 8, 128)
        let l = bank([1, 512], MLXArray(UInt32(0x0101_0101)), 8, 64)
        let pattern = (0 ..< 1024).map { UInt32($0 < 512 ? 0x2211_2211 : 0x1122_1122) }
        let r = bank([8, 1024, 256], MLXArray(pattern).reshaped(1, 1024, 1), 4, 64)
        guard
            let ref = Qwen4ExpAffineQMV.tryMoEFront(
                x: x, gate: g, up: u, gateLogit: l, routedGateUp: r, indices: ids, topK: 8,
                rowsAdjacent: true)
        else { return false }
        let select =
            routeOnce ? ids : MLXArray(scores).reshaped(rows, 256).asType(.bfloat16)
        let got = lanes(
            x, g, u, l, r, select: select, routes: !routeOnce, activationPrep: activationPrep)
        guard got.count >= 3 else { return false }
        return try matches([ref.swiglu, ref.gateLogit, ref.routed], Array(got.prefix(3)))
    }

    /// `lanesContractionMatches` for the launch over two windows: its eight
    /// rows against two four-row launches of the one-group front.
    static func pairedContractionMatches(
        _ launch: MLXFast.MLXFastKernel.Launch, packed: Bool = false
    ) throws -> Bool {
        var values = [Float](repeating: 0, count: 8 * 2048)
        var scores = [Float](repeating: 0, count: 8 * 256)
        for t in 0 ..< 8 {
            let i = t * 2048 + (t % 2) * 2
            values[i] = 1
            values[i + 1] = 0x1p-23
            for k in 0 ..< 8 { scores[t * 256 + k] = 4 + Float(k) * 0.5 }
        }
        let x = MLXArray(values).reshaped(2, 4, 2048).asType(.bfloat16)
        let logits = MLXArray(scores).reshaped(2, 4, 256).asType(.bfloat16)
        func bank(_ shape: [Int], _ pattern: MLXArray, _ bits: Int, _ gs: Int) -> Packed {
            let groups = Array(shape.dropLast()) + [2048 / gs]
            return (
                MLXArray.full(shape, values: pattern, dtype: .uint32),
                MLXArray.full(groups, values: MLXArray(Float(1.5)), dtype: .bfloat16),
                MLXArray.full(groups, values: MLXArray(Float(-1.5)), dtype: .bfloat16), bits, gs
            )
        }
        let g = bank([512, 512], MLXArray(UInt32(0x0202_0101)), 8, 128)
        let u = bank([512, 512], MLXArray(UInt32(0x0101_0202)), 8, 128)
        let l = bank([1, 512], MLXArray(UInt32(0x0101_0101)), 8, 64)
        let pattern = (0 ..< 1024).map { UInt32($0 < 512 ? 0x2211_2211 : 0x1122_1122) }
        let r = bank([8, 1024, 256], MLXArray(pattern).reshaped(1, 1024, 1), 4, 64)
        let window = { (a: MLXArray, i: Int) in contiguous(a[i ..< i + 1]) }
        var reference = [[MLXArray]]()
        for i in 0 ..< 2 {
            let select = window(logits, i).reshaped(4, 256)
            let one = lanes(window(x, i), g, u, l, r, select: select, routes: true)
            guard one.count == 5 else { return false }
            reference.append(one)
        }
        var inputs = [window(x, 0), window(x, 1)]
        for q in [g, u, l] { inputs += [q.weight, q.scales, q.biases] }
        if packed {
            guard let bank = Qwen4ExpPackedScales.pack(
                weight: r.weight, scales: r.scales, biases: r.biases)
            else { return false }
            inputs += [r.weight, bank.p, bank.nibbles, bank.table, bank.params]
        } else {
            inputs += [r.weight, r.scales, r.biases]
        }
        inputs += [window(logits, 0).reshaped(4, 256), window(logits, 1).reshaped(4, 256)]
        let got = launch(inputs)
        guard got.count == 5 else { return false }
        let axes = [1, 1, 0, 0, 0]
        let joined = axes.enumerated().map { i, axis in
            concatenated([reference[0][i], reference[1][i]], axis: axis)
        }
        return try matches(joined, got)
    }

    private static let lanesInputs = [
        "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l", "w_r", "s_r", "b_r",
    ]
    private static let laneSumsKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_lane_sums",
        inputNames: ["x"],
        outputNames: ["sums"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint kb = simdgroup_index_in_threadgroup;
            const uint b_idx = threadgroup_position_in_grid.z;
            const device T* xp = x + size_t(b_idx) * 2048u + size_t(kb) * 512u + size_t(lane) * 16u;
            float xv[16];
            sums[(size_t(b_idx) * 4u + kb) * 32u + lane] = stock_load_vector<T, 16, 4>(xp, xv);
            """,
        header: lanesHeader, ensureRowContiguous: true)
    private static let lanePrepXKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_lane_prep_x",
        inputNames: ["x"],
        outputNames: ["sums", "prep"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint kb = simdgroup_index_in_threadgroup;
            const uint b_idx = threadgroup_position_in_grid.z;
            const device T* xp = x + size_t(b_idx) * 2048u + size_t(kb) * 512u + size_t(lane) * 16u;
            float xv[16];
            const size_t idx = (size_t(b_idx) * 4u + kb) * 32u + lane;
            sums[idx] = stock_load_vector<T, 16, 4>(xp, xv);
            device float* dst = prep + idx * 16u;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 16; ++i) { dst[i] = xv[i]; }
            """,
        header: lanesHeader, ensureRowContiguous: true)
    private static let lanesKernelSpec: (source: String, header: String) = {
        let pattern =
            #"T value = T\(0\);\s*#pragma clang loop unroll\(full\)\s*"#
            + #"for \(int row = 0; row < 4; \+\+row\) \{\s*"#
            + #"const T reduced = T\(simd_sum\(sg == 0 \? gate\[row\] : up\[row\]\)\);\s*"#
            + #"if \(int\(lane\) == row\) \{ value = reduced; \}\s*\}"#
        let summed = Qwen4ExpLaneSums.on("front")
            ? Qwen4ExpLaneSums.replacingMatches(
                lanesSource, pattern,
                "T value = T(qwen4_lane_sum<4>(sg == 0 ? &gate[0] : &up[0], lane));",
                count: 2) : nil
        if Qwen4ExpLaneSums.on("front") {
            Qwen4ExpLaneSums.report("qwen4_moe_front_lanes", applied: summed != nil)
        }
        return (
            source: summed ?? lanesSource,
            header: summed == nil ? lanesHeader : lanesHeader + "\n" + Qwen4ExpLaneSums.header
        )
    }()
    private static let oneGroupKernelSpec: (source: String, header: String) = {
        let baseHeader = lanesHeader + "\n" + pairHeader
        let pattern =
            #"T g = T\(0\), u = T\(0\);\s*_Pragma\("clang loop unroll\(full\)"\)\s*"#
            + #"for \(int r = 0; r < QR; \+\+r\) \{\s*"#
            + #"const T a = T\(simd_sum\(gate\[r\]\)\); const T b = T\(simd_sum\(up\[r\]\)\);\s*"#
            + #"if \(int\(lane\) == r\) \{ g = a; u = b; \}\s*\}"#
        let summed = Qwen4ExpLaneSums.on("front")
            ? Qwen4ExpLaneSums.replacingMatches(
                oneGroupSource, pattern,
                """
                float v4[4] = {gate[0], gate[1], up[0], up[1]};
                const float s4 = qwen4_lane_sum<4>(v4, lane);
                const T g = T(s4);
                const T u = T(simd_shuffle_down(s4, ushort(2)));
                """,
                count: 2) : nil
        if Qwen4ExpLaneSums.on("front") {
            Qwen4ExpLaneSums.report("qwen4_moe_front_one_group", applied: summed != nil)
        }
        return (
            source: summed ?? oneGroupSource,
            header: summed == nil ? baseHeader : baseHeader + "\n" + Qwen4ExpLaneSums.header
        )
    }()
    private static let indexedLanesKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_lanes", inputNames: lanesInputs + ["idx"],
        outputNames: ["y", "yl", "yr"],
        source: lanesKernelSpec.source
            .replacingOccurrences(of: "/*EXPERT*/", with: "const uint expert = idx[slot];")
            .replacingOccurrences(of: "/*ROUTED_QMV*/", with: stockRoutedQMVSource),
        header: lanesKernelSpec.header, ensureRowContiguous: true)
    private static let routingLanesKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_lanes_routed", inputNames: lanesInputs + ["logits"],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: lanesKernelSpec.source
            .replacingOccurrences(of: "/*EXPERT*/", with: lanesRouteSource)
            .replacingOccurrences(of: "/*ROUTED_QMV*/", with: stockRoutedQMVSource),
        header: lanesKernelSpec.header, ensureRowContiguous: true)
    private static let routingLanesSumsKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_lanes_routed_sums", inputNames: lanesInputs + ["logits", "sums"],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: lanesKernelSpec.source
            .replacingOccurrences(of: "/*EXPERT*/", with: lanesRouteSource)
            .replacingOccurrences(of: "/*ROUTED_QMV*/", with: sumsRoutedQMVSource),
        header: lanesKernelSpec.header, ensureRowContiguous: true)
    private static let routingLanesPrepXKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_lanes_routed_prepx",
        inputNames: lanesInputs + ["logits", "sums", "prep"],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: lanesKernelSpec.source
            .replacingOccurrences(of: "/*EXPERT*/", with: lanesRouteSource)
            .replacingOccurrences(of: "/*ROUTED_QMV*/", with: prepXRoutedQMVSource),
        header: lanesKernelSpec.header, ensureRowContiguous: true)

    private static let oneGroupKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_one_group", inputNames: lanesInputs + ["logits"],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: oneGroupKernelSpec.source
            .replacingOccurrences(of: "/*EXPERT*/", with: scalarLaneRoute)
            .replacingOccurrences(of: "/*ROUTED_PAIR*/", with: stockRoutedPairSource),
        header: oneGroupKernelSpec.header, ensureRowContiguous: true)

    private static let oneGroupR4Kernel: MLXFast.MLXFastKernel? = {
        var text = oneGroupKernelSpec.source
            .replacingOccurrences(of: "/*EXPERT*/", with: scalarLaneRoute)
            .replacingOccurrences(of: "/*ROUTED_PAIR*/", with: stockRoutedPairSource)
        guard !text.contains("/*"),
            text.components(separatedBy: "constexpr int QR = 2;").count == 2
        else { return nil }
        text = text.replacingOccurrences(of: "constexpr int QR = 2;", with: "constexpr int QR = 4;")
        if text.contains("qwen4_lane_sum<4>(v4, lane)") {
            text = text
                .replacingOccurrences(
                    of: "float v4[4] = {gate[0], gate[1], up[0], up[1]};",
                    with: "float v4[8] = {gate[0], gate[1], gate[2], gate[3], up[0], up[1], up[2], up[3]};")
                .replacingOccurrences(
                    of: "qwen4_lane_sum<4>(v4, lane)", with: "qwen4_lane_sum<8>(v4, lane)")
                .replacingOccurrences(
                    of: "simd_shuffle_down(s4, ushort(2))", with: "simd_shuffle_down(s4, ushort(4))")
        }
        return MLXFast.metalKernel(
            name: "qwen4_moe_front_one_group_r4", inputNames: lanesInputs + ["logits"],
            outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
            source: text, header: oneGroupKernelSpec.header, ensureRowContiguous: true)
    }()
    /// `oneGroupKernel` for a window of two or three rows (`Qwen4ExpSmallRows`) with
    /// `groups` rows of one tile in a threadgroup (they share no memory, only the
    /// start) and `rows` gate and up rows a SIMD group. Nil where the text is not
    /// as expected.
    private static func makeShapedKernel(rows: Int, groups: Int) -> MLXFast.MLXFastKernel? {
        var source = oneGroupSource
        let edits = [
            ("constexpr int QR = 2;", "constexpr int QR = \(rows);"),
            (
                "const uint b_idx = threadgroup_position_in_grid.y;",
                "const uint b_idx = threadgroup_position_in_grid.y * \(groups)"
                    + " + simdgroup_index_in_threadgroup;"
            ),
        ]
        for (old, new) in edits {
            guard source.components(separatedBy: old).count == 2 else { return nil }
            source = source.replacingOccurrences(of: old, with: new)
        }
        var header = lanesHeader + "\n" + pairHeader
        if Qwen4ExpLaneSums.on("front") {
            let pattern =
                #"T g = T\(0\), u = T\(0\);\s*_Pragma\("clang loop unroll\(full\)"\)\s*"#
                + #"for \(int r = 0; r < QR; \+\+r\) \{\s*"#
                + #"const T a = T\(simd_sum\(gate\[r\]\)\); const T b = T\(simd_sum\(up\[r\]\)\);\s*"#
                + #"if \(int\(lane\) == r\) \{ g = a; u = b; \}\s*\}"#
            guard
                let summed = Qwen4ExpLaneSums.replacingMatches(
                    source, pattern,
                    """
                    float both[2 * QR];
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < QR; ++r) { both[r] = gate[r]; both[QR + r] = up[r]; }
                    const float own_sum = qwen4_lane_sum<2 * QR>(both, lane);
                    const T g = T(own_sum);
                    const T u = T(simd_shuffle_down(own_sum, ushort(QR)));
                    """, count: 2)
            else { return nil }
            source = summed
            header += "\n" + Qwen4ExpLaneSums.header
        }
        return MLXFast.metalKernel(
            name: "qwen4_moe_front_small_r\(rows)_sg\(groups)", inputNames: lanesInputs + ["logits"],
            outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
            source: source
                .replacingOccurrences(of: "/*EXPERT*/", with: scalarLaneRoute)
                .replacingOccurrences(of: "/*ROUTED_PAIR*/", with: stockRoutedPairSource),
            header: header, ensureRowContiguous: true)
    }
    private static let smallKernels: [Int: MLXFast.MLXFastKernel] = {
        var kernels = [Int: MLXFast.MLXFastKernel]()
        for rows in 2 ... 3 {
            guard let shape = Qwen4ExpSmallRows.frontShape(rows: rows),
                let kernel = makeShapedKernel(rows: shape.rows, groups: shape.groups)
            else { continue }
            kernels[rows] = kernel
        }
        return kernels
    }()
    /// Widths whose opt-in shape passed the load-time comparison. While one is
    /// being compared it is in the set as well.
    nonisolated(unsafe) static var smallShapes = Set<Int>()
    static func offersSmallShape(rows: Int) -> Bool { smallKernels[rows] != nil }

    /// The one-group front with the routed bank read from the packed copy: the
    /// same source with the scale/bias pointers and the pair call replaced.
    /// `src` (a one-group source with `/*ROUTED_PAIR*/`) reading the routed bank
    /// from `p_r`, `n_r`, `t_r`, `q_r` in place of `s_r` and `b_r`; nil if the
    /// text is not as expected.
    private static func packedRoutedSource(_ src: String) -> String? {
        let defs = "const device T* se = s_r + base * 32;"
        let defb = "const device T* be = b_r + base * 32;"
        guard src.components(separatedBy: defs).count == 2,
            src.components(separatedBy: defb).count == 2,
            src.components(separatedBy: "/*ROUTED_PAIR*/").count == 2
        else { return nil }
        let call = """
              pair_rows_sb20<T, BITS_R, GS_R, 2, K_SIZE, QR>(x_row, we, pe, ne,
                  we + size_t(I_SIZE) * 256, pe + size_t(I_SIZE) * 32, ne + size_t(I_SIZE) * 4,
                  out_row, lane, gate, up, q_r[0], q_r[1], t_r);
            """
        return src
            .replacingOccurrences(
                of: defs,
                with: "const device uint16_t* pe = p_r + base * 32; const device uint32_t* ne = n_r + base * 4;")
            .replacingOccurrences(of: defb, with: "")
            .replacingOccurrences(of: "/*ROUTED_PAIR*/", with: call)
    }
    private static let packedHeader =
        oneGroupKernelSpec.header + "\n" + Qwen4ExpPackedScales.header + "\n"
        + Qwen4ExpPackedScales.pairHeader
    private static let packedOneGroupKernel: MLXFast.MLXFastKernel? = {
        guard oneGroupKernelSpec.source.components(separatedBy: "/*EXPERT*/").count == 2,
            let routed = packedRoutedSource(oneGroupKernelSpec.source)
        else { return nil }
        let text = routed.replacingOccurrences(of: "/*EXPERT*/", with: scalarLaneRoute)
        guard !text.contains("/*") else { return nil }
        return MLXFast.metalKernel(
            name: "qwen4_moe_front_one_group_sb20",
            inputNames: [
                "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l", "w_r",
                "p_r", "n_r", "t_r", "q_r", "logits",
            ],
            outputNames: ["y", "yl", "yr", "ids_out", "scores_out"], source: text,
            header: packedHeader, ensureRowContiguous: true)
    }()
    private static let oneGroupSumsKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_one_group_sums", inputNames: lanesInputs + ["logits", "sums"],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: oneGroupKernelSpec.source
            .replacingOccurrences(of: "/*EXPERT*/", with: scalarLaneRoute)
            .replacingOccurrences(of: "/*ROUTED_PAIR*/", with: sumsRoutedPairSource),
        header: oneGroupKernelSpec.header, ensureRowContiguous: true)
    private static let oneGroupPrepXKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_one_group_prepx",
        inputNames: lanesInputs + ["logits", "sums", "prep"],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: oneGroupKernelSpec.source
            .replacingOccurrences(of: "/*EXPERT*/", with: scalarLaneRoute)
            .replacingOccurrences(of: "/*ROUTED_PAIR*/", with: prepXRoutedPairSource),
        header: oneGroupKernelSpec.header, ensureRowContiguous: true)

    private static let stockRoutedPairSource = """
          pair_rows<T, BITS_R, GS_R, 2, K_SIZE, QR>(x_row, we, se, be,
              we + size_t(I_SIZE) * 256, se + size_t(I_SIZE) * 32, be + size_t(I_SIZE) * 32, out_row, lane, gate, up);
        """
    private static let sumsRoutedPairSource = """
          const device float* sums_row = sums + size_t(b_idx) * 128u;
          pair_rows_sums<T, BITS_R, GS_R, 2, K_SIZE, QR>(x_row, sums_row, we, se, be,
              we + size_t(I_SIZE) * 256, se + size_t(I_SIZE) * 32, be + size_t(I_SIZE) * 32, out_row, lane, gate, up);
        """
    private static let prepXRoutedPairSource = """
          const device float* sums_row = sums + size_t(b_idx) * 128u;
          const device float* prep_row = prep + size_t(b_idx) * (128u * 16u);
          pair_rows_prepped<T, BITS_R, GS_R, 2, K_SIZE, QR>(sums_row, prep_row, we, se, be,
              we + size_t(I_SIZE) * 256, se + size_t(I_SIZE) * 32, be + size_t(I_SIZE) * 32, out_row, lane, gate, up);
        """
    private static let stockRoutedQMVSource = """
            if (sg == 0) {
              stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
                  x_row, we, se, be, out_row, lane, gate);
            } else {
              stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
                  x_row, (const device uint32_t*)((const device uint8_t*)we + size_t(I_SIZE) * row_w),
                  se + size_t(I_SIZE) * row_g, be + size_t(I_SIZE) * row_g, out_row, lane, up);
            }
        """
    private static let sumsRoutedQMVSource = """
            const device float* sums_row = sums + size_t(b_idx) * 128u;
            if (sg == 0) {
              stock_qmv_fast_rows_sums<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
                  x_row, sums_row, we, se, be, out_row, lane, gate);
            } else {
              stock_qmv_fast_rows_sums<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
                  x_row, sums_row,
                  (const device uint32_t*)((const device uint8_t*)we + size_t(I_SIZE) * row_w),
                  se + size_t(I_SIZE) * row_g, be + size_t(I_SIZE) * row_g, out_row, lane, up);
            }
        """
    private static let prepXRoutedQMVSource = """
            const device float* sums_row = sums + size_t(b_idx) * 128u;
            const device float* prep_row = prep + size_t(b_idx) * (128u * 16u);
            if (sg == 0) {
              stock_qmv_fast_rows_prepped<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
                  sums_row, prep_row, we, se, be, out_row, lane, gate);
            } else {
              stock_qmv_fast_rows_prepped<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
                  sums_row, prep_row,
                  (const device uint32_t*)((const device uint8_t*)we + size_t(I_SIZE) * row_w),
                  se + size_t(I_SIZE) * row_g, be + size_t(I_SIZE) * row_g, out_row, lane, up);
            }
        """

    private static let oneGroupSource = """
        constexpr int QR = 2;
        constexpr int BITS = 8, GS = 128, BITS2 = 8, GS2 = 64, BITS_R = 4, GS_R = 64;
        constexpr int K_SIZE = 2048, N_SIZE = 512, N2_SIZE = 1, I_SIZE = 512, TOPK = 8;
        constexpr bool EARLY_RANKS = true;
        constexpr int N_TILES = N_SIZE / QR;
        const uint n_tile = threadgroup_position_in_grid.z;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint sg = 0;
        const uint lane = thread_index_in_simdgroup;
        const device T* x_row = x + int(b_idx) * K_SIZE;
        float gate[QR] = {}; float up[QR] = {};
        if (int(n_tile) < N_TILES) {
          const int out_row = int(n_tile) * QR;
          pair_rows<T, BITS, GS, PPT, K_SIZE, QR>(x_row, w_g, s_g, b_g, w_u, s_u, b_u, out_row, lane, gate, up);
          T g = T(0), u = T(0);
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < QR; ++r) {
            const T a = T(simd_sum(gate[r])); const T b = T(simd_sum(up[r]));
            if (int(lane) == r) { g = a; u = b; }
          }
          if (lane < QR) {
            const T sv = Qwen4SharedSigmoid()(g);
            const T v = g * sv;
            y[int(b_idx) * N_SIZE + out_row + int(lane)] = v * u;
          }
        } else if (int(n_tile) == N_TILES) {
          float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          qwen4_qmv_rows<T, BITS2, GS2, PPT2, K_SIZE, N2_SIZE>(x_row, w_l, s_l, b_l, 0, lane, logit);
          const float r = simd_sum(logit[0]);
          if (lane == 0) { yl[int(b_idx)] = T(r); }
        } else {
          const int t = int(n_tile) - N_TILES - 1;
          constexpr int BT = BAND * 4 / QR;
          const int in_band = t % (BT * TOPK);
          const int k = in_band / BT;
          const int out_row = (t / (BT * TOPK) * BT + in_band % BT) * QR;
          const int slot = int(b_idx) * TOPK + k;
          /*EXPERT*/
          const size_t base = size_t(expert) * size_t(2 * I_SIZE);
          const device uint32_t* we = w_r + base * 256;
          const device T* se = s_r + base * 32;
          const device T* be = b_r + base * 32;
          /*ROUTED_PAIR*/
          T g = T(0), u = T(0);
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < QR; ++r) {
            const T a = T(simd_sum(gate[r])); const T b = T(simd_sum(up[r]));
            if (int(lane) == r) { g = a; u = b; }
          }
          if (lane < QR) {
            const T sv = Qwen4SharedSigmoid()(g);
            const T v = g * sv;
            yr[size_t(slot) * I_SIZE + out_row + int(lane)] = v * u;
          }
        }
        """

    // `stock_qmv_fast_rows` for RR gate rows and RR up rows over one input.
    // With `frontVecEnabled`: vectorized `packed_ushort4` activation loads,
    // reads-first `packed_uint2` weight loads across all RR gate+up rows, and
    // `half4` 8-bit decode. Bit-exact with the scalar path.
    private static let pairHeader: String = {
        let helpers = """
            static_assert(alignof(packed_uint2) == 4 && alignof(packed_ushort4) == 2,
                          "packed loads need scalar alignment");

            template <typename T>
            inline float pair_load_vector4(const device T* x, thread float* xt) {
              float sum = 0.0f;
              const device packed_ushort4* xa = (const device packed_ushort4*)x;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                const float4 vx = float4(as_type<vec<T, 4>>(ushort4(xa[j])));
                sum += vx[0] + vx[1] + vx[2] + vx[3];
                xt[4 * j] = vx[0];
                xt[4 * j + 1] = vx[1] / 16.0f;
                xt[4 * j + 2] = vx[2] / 256.0f;
                xt[4 * j + 3] = vx[3] / 4096.0f;
              }
              return sum;
            }

            template <typename T>
            inline float pair_load_vector8(const device T* x, thread float* xt) {
              float sum = 0.0f;
              const device packed_ushort4* xa = (const device packed_ushort4*)x;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 2; ++j) {
                const float4 vx = float4(as_type<vec<T, 4>>(ushort4(xa[j])));
                sum += vx[0];
                sum += vx[1];
                sum += vx[2];
                sum += vx[3];
                xt[4 * j] = vx[0];
                xt[4 * j + 1] = vx[1];
                xt[4 * j + 2] = vx[2];
                xt[4 * j + 3] = vx[3];
              }
              return sum;
            }

            inline float pair_qdot4(
                uint2 pw, const thread float* xt, float scale, float bias, float sum) {
              const ushort4 ws = as_type<ushort4>(pw);
              float accum = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 4; ++i) {
            #if QWEN4_MAGIC_DECODE
                accum +=
                    (xt[4 * i] * qwen4_magic_u(uint(ws[i]) & 0x000fu)
                     + xt[4 * i + 1] * qwen4_magic_u(uint(ws[i]) & 0x00f0u)
                     + xt[4 * i + 2] * qwen4_magic_u(uint(ws[i]) & 0x0f00u)
                     + xt[4 * i + 3] * qwen4_magic_u(uint(ws[i]) & 0xf000u));
            #else
                accum +=
                    (xt[4 * i] * (ws[i] & 0x000f)
                     + xt[4 * i + 1] * (ws[i] & 0x00f0)
                     + xt[4 * i + 2] * (ws[i] & 0x0f00)
                     + xt[4 * i + 3] * (ws[i] & 0xf000));
            #endif
              }
              return scale * accum + sum * bias;
            }

            inline float pair_qdot8(
                uint2 pw, const thread float* xt, float scale, float bias, float sum) {
              const half4 lo = half4(as_type<uchar4>(pw.x));
              const half4 hi = half4(as_type<uchar4>(pw.y));
              float accum = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) accum += xt[j] * float(lo[j]);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) accum += xt[4 + j] * float(hi[j]);
              return scale * accum + sum * bias;
            }

            """
        let vecPairRows = """
            template <typename T, int BITS, int GS, int PPT, int K, int RR>
            inline void pair_rows(const device T* x_row, const device uint32_t* wg, const device T* sg_, const device T* bg_,
                const device uint32_t* wu, const device T* su_, const device T* bu_, int out_row, uint lane,
                thread float* gate, thread float* up) {
              constexpr int PF = qmv_pack_factor<BITS>();
              constexpr int BP = qmv_bytes_per_pack<BITS>();
              constexpr int VPT = PF * PPT;
              constexpr int BLOCK = VPT * 32;
              constexpr int STEP = GS / VPT;
              constexpr int WB = K * BP / PF, WG = K / GS;
              const device uint8_t* g8 = (const device uint8_t*)wg + out_row * WB + int(lane) * PPT * BP;
              const device uint8_t* u8 = (const device uint8_t*)wu + out_row * WB + int(lane) * PPT * BP;
              const int gi = out_row * WG + int(lane) / STEP;
              const device T* xp = x_row + int(lane) * VPT;
              if constexpr (PPT == 2 && (BITS == 4 || BITS == 8)) {
                for (int k = 0; k < K; k += BLOCK) {
                  uint2 gw[RR], uw[RR];
                  T gs_r[RR], gb_r[RR], us_r[RR], ub_r[RR];
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < RR; ++r) {
                    const int o = r * WB + k / PF * BP, q = gi + r * WG + k / GS;
                    gw[r] = uint2(*(const device packed_uint2*)(g8 + o));
                    uw[r] = uint2(*(const device packed_uint2*)(u8 + o));
                    gs_r[r] = sg_[q]; gb_r[r] = bg_[q];
                    us_r[r] = su_[q]; ub_r[r] = bu_[q];
                  }
                  float xv[VPT];
                  float sum;
                  if constexpr (BITS == 4) {
                    sum = pair_load_vector4<T>(xp + k, xv);
                  } else {
                    sum = pair_load_vector8<T>(xp + k, xv);
                  }
                  _Pragma("clang loop unroll(full)")
                  for (int r = 0; r < RR; ++r) {
                    if constexpr (BITS == 4) {
                      gate[r] += pair_qdot4(gw[r], xv, float(gs_r[r]), float(gb_r[r]), sum);
                      up[r] += pair_qdot4(uw[r], xv, float(us_r[r]), float(ub_r[r]), sum);
                    } else {
                      gate[r] += pair_qdot8(gw[r], xv, float(gs_r[r]), float(gb_r[r]), sum);
                      up[r] += pair_qdot8(uw[r], xv, float(us_r[r]), float(ub_r[r]), sum);
                    }
                  }
                }
                return;
              }
              for (int k = 0; k < K; k += BLOCK) {
                float xv[VPT];
                const float sum = stock_load_vector<T, VPT, BITS>(xp + k, xv);
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < RR; ++r) {
                  const int o = r * WB + k / PF * BP, q = gi + r * WG + k / GS;
                  gate[r] += qmv_qdot<VPT, BITS>(g8 + o, xv, float(sg_[q]), float(bg_[q]), sum);
                  up[r] += qmv_qdot<VPT, BITS>(u8 + o, xv, float(su_[q]), float(bu_[q]), sum);
                }
              }
            }
            """
        let stockPairRows = """
            template <typename T, int BITS, int GS, int PPT, int K, int RR>
            inline void pair_rows(const device T* x_row, const device uint32_t* wg, const device T* sg_, const device T* bg_,
                const device uint32_t* wu, const device T* su_, const device T* bu_, int out_row, uint lane,
                thread float* gate, thread float* up) {
              constexpr int PF = qmv_pack_factor<BITS>();
              constexpr int BP = qmv_bytes_per_pack<BITS>();
              constexpr int VPT = PF * PPT;
              constexpr int BLOCK = VPT * 32;
              constexpr int STEP = GS / VPT;
              constexpr int WB = K * BP / PF, WG = K / GS;
              const device uint8_t* g8 = (const device uint8_t*)wg + out_row * WB + int(lane) * PPT * BP;
              const device uint8_t* u8 = (const device uint8_t*)wu + out_row * WB + int(lane) * PPT * BP;
              const int gi = out_row * WG + int(lane) / STEP;
              const device T* xp = x_row + int(lane) * VPT;
              for (int k = 0; k < K; k += BLOCK) {
                float xv[VPT];
                const float sum = stock_load_vector<T, VPT, BITS>(xp + k, xv);
                _Pragma("clang loop unroll(full)")
                for (int r = 0; r < RR; ++r) {
                  const int o = r * WB + k / PF * BP, q = gi + r * WG + k / GS;
                  gate[r] += qmv_qdot<VPT, BITS>(g8 + o, xv, float(sg_[q]), float(bg_[q]), sum);
                  up[r] += qmv_qdot<VPT, BITS>(u8 + o, xv, float(su_[q]), float(bu_[q]), sum);
                }
              }
            }
            """
        return helpers + (frontVecEnabled ? vecPairRows : stockPairRows) + """

        template <typename T, int BITS, int GS, int PPT, int K, int RR>
        inline void pair_rows_sums(
            const device T* x_row, const device float* sums_row,
            const device uint32_t* wg, const device T* sg_, const device T* bg_,
            const device uint32_t* wu, const device T* su_, const device T* bu_,
            int out_row, uint lane, thread float* gate, thread float* up) {
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int STEP = GS / VPT;
          constexpr int WB = K * BP / PF, WG = K / GS;
          const device uint8_t* g8 = (const device uint8_t*)wg + out_row * WB + int(lane) * PPT * BP;
          const device uint8_t* u8 = (const device uint8_t*)wu + out_row * WB + int(lane) * PPT * BP;
          const int gi = out_row * WG + int(lane) / STEP;
          const device T* xp = x_row + int(lane) * VPT;
          for (int k = 0, kb = 0; k < K; k += BLOCK, ++kb) {
            float xv[VPT];
            const float sum = sums_row[kb * 32 + int(lane)];
            const device T* xk = xp + k;
            for (int i = 0; i < VPT; i += 4) {
              xv[i] = xk[i];
              xv[i + 1] = xk[i + 1] / 16.0f;
              xv[i + 2] = xk[i + 2] / 256.0f;
              xv[i + 3] = xk[i + 3] / 4096.0f;
            }
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < RR; ++r) {
              const int o = r * WB + k / PF * BP, q = gi + r * WG + k / GS;
              gate[r] += qmv_qdot<VPT, BITS>(g8 + o, xv, float(sg_[q]), float(bg_[q]), sum);
              up[r] += qmv_qdot<VPT, BITS>(u8 + o, xv, float(su_[q]), float(bu_[q]), sum);
            }
          }
        }

        template <typename T, int BITS, int GS, int PPT, int K, int RR>
        inline void pair_rows_prepped(
            const device float* sums_row, const device float* prep_row,
            const device uint32_t* wg, const device T* sg_, const device T* bg_,
            const device uint32_t* wu, const device T* su_, const device T* bu_,
            int out_row, uint lane, thread float* gate, thread float* up) {
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int STEP = GS / VPT;
          constexpr int WB = K * BP / PF, WG = K / GS;
          const device uint8_t* g8 = (const device uint8_t*)wg + out_row * WB + int(lane) * PPT * BP;
          const device uint8_t* u8 = (const device uint8_t*)wu + out_row * WB + int(lane) * PPT * BP;
          const int gi = out_row * WG + int(lane) / STEP;
          for (int k = 0, kb = 0; k < K; k += BLOCK, ++kb) {
            const int slot = kb * 32 + int(lane);
            const float sum = sums_row[slot];
            float xv[VPT];
            const device float* pv = prep_row + slot * VPT;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < VPT; ++i) { xv[i] = pv[i]; }
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < RR; ++r) {
              const int o = r * WB + k / PF * BP, q = gi + r * WG + k / GS;
              gate[r] += qmv_qdot<VPT, BITS>(g8 + o, xv, float(sg_[q]), float(bg_[q]), sum);
              up[r] += qmv_qdot<VPT, BITS>(u8 + o, xv, float(su_[q]), float(bu_[q]), sum);
            }
          }
        }

        """
    }()

    private static let pairedDedupRouteSource = """
        const uint b_idx = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = b_idx * 32u + lane;
        threadgroup uint tg_ids[64];
        threadgroup atomic_uint tg_mask[256];
        threadgroup atomic_uint tg_ranks[256];
        threadgroup uint sg_totals[8];

        atomic_store_explicit(&tg_mask[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_ranks[tid], 0u, memory_order_relaxed);

        {
          float v0[4];
          float v1[4];
          const device T* in = (b_idx < 4u ? logits : logits2) + size_t(b_idx & 3u) * 256u;
          for (int i = 0; i < 4; ++i) {
            v0[i] = float(in[int(lane) * 4 + i]);
            v1[i] = float(in[(32 + int(lane)) * 4 + i]);
          }
          float m0 = -metal::numeric_limits<float>::max();
          float m1 = -metal::numeric_limits<float>::max();
          for (int i = 0; i < 4; ++i) {
            m0 = (m0 < v0[i]) ? v0[i] : m0;
            m1 = (m1 < v1[i]) ? v1[i] : m1;
          }
          m0 = simd_max(m0);
          m1 = simd_max(m1);
          const float maxval = simd_max(
              lane == 0 ? m0 : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
          float n0 = 0.0f;
          float n1 = 0.0f;
          for (int i = 0; i < 4; ++i) {
            float e0 = metal::fast::exp(v0[i] - maxval);
            v0[i] = e0;
            n0 += e0;
            float e1 = metal::fast::exp(v1[i] - maxval);
            v1[i] = e1;
            n1 += e1;
          }
          n0 = simd_sum(n0);
          n1 = simd_sum(n1);
          const float normalizer = 1.0f / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));
          uint keys[8];
          for (int i = 0; i < 4; ++i) {
            const float p0 = float(bfloat(v0[i] * normalizer));
            const float p1 = float(bfloat(v1[i] * normalizer));
            keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
            keys[4 + i] = (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
          }
          uint own = 0u;
          for (int rank = 0; rank < 8; ++rank) {
            uint best = 0u;
            for (int j = 0; j < 8; ++j) { best = max(best, keys[j]); }
            const uint winner = simd_max(best);
            for (int j = 0; j < 8; ++j) { if (keys[j] == winner) keys[j] = 0u; }
            if (int(lane) == 7 - rank) own = winner - 1u;
          }
          const float prob = as_type<float>(own & 0xFFFF0000u);
          bfloat denominator = bfloat(0.0f);
          for (int output = 0; output < 8; ++output) {
            denominator = bfloat(float(denominator) + simd_shuffle(prob, ushort(output)));
          }
          if (lane < 8u) {
            const uint eid = own & 0xFFFFu;
            ids_out[b_idx * 8u + lane] = eid;
            scores_out[b_idx * 8u + lane] = bfloat(prob / float(denominator));
            tg_ids[b_idx * 8u + lane] = eid;
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
          const uint tok = tid >> 3;
          const uint rnk = tid & 7u;
          const uint eid = tg_ids[tid];
          atomic_fetch_or_explicit(&tg_mask[eid], 1u << tok, memory_order_relaxed);
          atomic_fetch_or_explicit(&tg_ranks[eid], rnk << (4u * tok), memory_order_relaxed);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint m = atomic_load_explicit(&tg_mask[tid], memory_order_relaxed);
        const uint hit = m != 0u ? 1u : 0u;
        const uint local_off = simd_prefix_exclusive_sum(hit);
        if (lane == 31u) {
          sg_totals[b_idx] = local_off + hit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b_idx == 0u) {
          const uint sg_c = lane < 8u ? sg_totals[lane] : 0u;
          const uint sg_base = simd_prefix_exclusive_sum(sg_c);
          if (lane < 8u) { sg_totals[lane] = sg_base; }
          if (lane == 7u) { u_count[0] = sg_base + sg_c; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hit != 0u) {
          const uint out_idx = sg_totals[b_idx] + local_off;
          u_info[out_idx] = tid | (m << 8u);
          u_ranks[out_idx] = atomic_load_explicit(&tg_ranks[tid], memory_order_relaxed);
        }
        """

    private static let dedupFrontHelpers = """
        template <typename T>
        inline void step_shared8_1row(
            const device T* xp,
            half4 gw_lo, half4 gw_hi, half4 uw_lo, half4 uw_hi,
            float gs, float gb, float us, float ub,
            thread float& g_acc, thread float& u_acc) {
          const device packed_ushort4* xa = (const device packed_ushort4*)xp;
          float sum = 0.0f, ag = 0.0f, au = 0.0f;
          {
            const float4 vx = float4(as_type<vec<T, 4>>(ushort4(xa[0])));
            sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) { ag += vx[i] * float(gw_lo[i]); au += vx[i] * float(uw_lo[i]); }
          }
          {
            const float4 vx = float4(as_type<vec<T, 4>>(ushort4(xa[1])));
            sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) { ag += vx[i] * float(gw_hi[i]); au += vx[i] * float(uw_hi[i]); }
          }
          g_acc += gs * ag + sum * gb;
          u_acc += us * au + sum * ub;
        }

        template <typename T>
        inline void step_routed4_1row(
            const device T* xp, uint2 gw, uint2 uw, T gs, T gb, T us, T ub,
            thread float& g_acc, thread float& u_acc) {
          const device packed_ushort4* xa = (const device packed_ushort4*)xp;
          float sum = 0.0f, ag = 0.0f, au = 0.0f;
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 4; ++j) {
            const float4 vx = float4(as_type<vec<T, 4>>(ushort4(xa[j])));
            sum += vx[0] + vx[1] + vx[2] + vx[3];
            const float x0 = vx[0], x1 = vx[1] / 16.0f, x2v = vx[2] / 256.0f, x3v = vx[3] / 4096.0f;
            const uint sh = uint(j & 1) * 16u;
            const uint wg = ((j < 2) ? gw.x : gw.y) >> sh;
            const uint wu = ((j < 2) ? uw.x : uw.y) >> sh;
        #if QWEN4_MAGIC_DECODE
            ag += (x0 * qwen4_magic_u(wg & 0x000fu) + x1 * qwen4_magic_u(wg & 0x00f0u)
                 + x2v * qwen4_magic_u(wg & 0x0f00u) + x3v * qwen4_magic_u(wg & 0xf000u));
            au += (x0 * qwen4_magic_u(wu & 0x000fu) + x1 * qwen4_magic_u(wu & 0x00f0u)
                 + x2v * qwen4_magic_u(wu & 0x0f00u) + x3v * qwen4_magic_u(wu & 0xf000u));
        #else
            ag += (x0 * (wg & 0x000fu) + x1 * (wg & 0x00f0u) + x2v * (wg & 0x0f00u) + x3v * (wg & 0xf000u));
            au += (x0 * (wu & 0x000fu) + x1 * (wu & 0x00f0u) + x2v * (wu & 0x0f00u) + x3v * (wu & 0xf000u));
        #endif
          }
          g_acc += float(gs) * ag + sum * float(gb);
          u_acc += float(us) * au + sum * float(ub);
        }
        """

    private static let pairedDedupFrontSource = """
        const uint tile = threadgroup_position_in_grid.z;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        if (tile < 128u) {
          const uint out_row = tile * 4u + sg;
          const device uint8_t* g8 = (const device uint8_t*)w_g + size_t(out_row) * 2048u + size_t(lane) * 8u;
          const device uint8_t* u8 = (const device uint8_t*)w_u + size_t(out_row) * 2048u + size_t(lane) * 8u;
          const int gi = int(out_row) * 16 + int(lane >> 4);
          float gate[8] = {}; float up[8] = {};
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 2048; k += 256) {
            const int q = gi + (k >> 7);
            const uint2 gw = uint2(*(const device packed_uint2*)(g8 + k));
            const uint2 uw = uint2(*(const device packed_uint2*)(u8 + k));
            const half4 glo = half4(as_type<uchar4>(gw.x)), ghi = half4(as_type<uchar4>(gw.y));
            const half4 ulo = half4(as_type<uchar4>(uw.x)), uhi = half4(as_type<uchar4>(uw.y));
            const float gs = float(s_g[q]), gb = float(b_g[q]), us = float(s_u[q]), ub = float(b_u[q]);
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 8; ++t) {
              step_shared8_1row<T>(
                  (t < 4 ? x : x2) + size_t(t & 3) * 2048u + size_t(k) + size_t(lane) * 8u,
                  glo, ghi, ulo, uhi, gs, gb, us, ub, gate[t], up[t]);
            }
          }
          float flat[16] = {};
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < 8; ++t) { flat[t] = gate[t]; flat[8 + t] = up[t]; }
          const float s = qwen4_lane_sum<16>(flat, lane);
          const float uv_f = simd_shuffle_down(s, ushort(8));
          if (lane < 8u) {
            const T gv = T(s), uv = T(uv_f);
            y[size_t(lane) * 512u + out_row] = (gv * Qwen4SharedSigmoid()(gv)) * uv;
          }
          return;
        }
        if (tile == 128u) {
          if (sg != 0u) { return; }
          float acc[8] = {};
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 2048; k += 128) {
            const uint word = w_l[(k >> 2) + int(lane)];
            const int q = (k >> 6) + int(lane >> 4);
            const float sc = float(s_l[q]), bs = float(b_l[q]);
            const half4 w4 = half4(as_type<uchar4>(word));
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 8; ++t) {
              const device T* xp = (t < 4 ? x : x2) + size_t(t & 3) * 2048u + size_t(k) + size_t(lane) * 4u;
              const float4 vx = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)xp)));
              float sum = 0.0f; sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
              float accum = 0.0f;
              accum += vx[0] * float(w4[0]); accum += vx[1] * float(w4[1]);
              accum += vx[2] * float(w4[2]); accum += vx[3] * float(w4[3]);
              acc[t] += sc * accum + sum * bs;
            }
          }
          const float val = qwen4_lane_sum<8>(acc, lane);
          if (lane < 8u) { yl[lane] = T(val); }
          return;
        }
        const uint t_idx = tile - 129u, u = t_idx >> 7;
        if (u >= u_count[0]) { return; }
        const uint out_row = (t_idx & 127u) * 4u + sg;
        const uint info = u_info[u], row_idx = (info & 0xFFu) * 1024u + out_row;
        uint rem = (info >> 8u) & 0xFFu;
        const uint ranks = u_ranks[u];
        while (rem != 0u) {
          uint pack_t = 0u, cnt = 0u;
          _Pragma("clang loop unroll(full)")
          for (uint i = 0; i < 4u; ++i) {
            if (rem != 0u) { pack_t |= (ctz(rem) << (i * 4u)); rem &= rem - 1u; cnt += 1u; }
          }
          float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 2048; k += 512) {
            const device uint8_t* g8 = (const device uint8_t*)w_r
                + size_t(row_idx) * 1024u + size_t(lane) * 8u + size_t(k >> 1);
            const size_t q = size_t(row_idx) * 32u + size_t(lane >> 2) + size_t(k >> 6);
            const uint2 gw = uint2(*(const device packed_uint2*)(g8));
            const uint2 uw = uint2(*(const device packed_uint2*)(g8 + 512u * 1024u));
            const T gs = s_r[q], gb = b_r[q], us = s_r[q + 512u * 32u], ub = b_r[q + 512u * 32u];
            const size_t xl = size_t(k) + size_t(lane) * 16u;
            const uint t0 = pack_t & 7u;
            step_routed4_1row<T>((t0 < 4u ? x : x2) + size_t(t0 & 3u) * 2048u + xl, gw, uw, gs, gb, us, ub, g0, u0);
            if (cnt > 1u) { const uint t1 = (pack_t >> 4u) & 7u; step_routed4_1row<T>((t1 < 4u ? x : x2) + size_t(t1 & 3u) * 2048u + xl, gw, uw, gs, gb, us, ub, g1, u1); }
            if (cnt > 2u) { const uint t2 = (pack_t >> 8u) & 7u; step_routed4_1row<T>((t2 < 4u ? x : x2) + size_t(t2 & 3u) * 2048u + xl, gw, uw, gs, gb, us, ub, g2, u2); }
            if (cnt > 3u) { const uint t3 = (pack_t >> 12u) & 7u; step_routed4_1row<T>((t3 < 4u ? x : x2) + size_t(t3 & 3u) * 2048u + xl, gw, uw, gs, gb, us, ub, g3, u3); }
          }
          float flat[8] = {g0, g1, g2, g3, u0, u1, u2, u3};
          const float s8 = qwen4_lane_sum<8>(flat, lane);
          const float u8v = simd_shuffle_down(s8, ushort(4));
          if (lane < cnt) {
            const uint ti = (pack_t >> (lane * 4u)) & 7u;
            const uint slot = ti * 8u + ((ranks >> (4u * ti)) & 0xFu);
            const T gv = T(s8), uv = T(u8v);
            yr[size_t(slot) * 512u + out_row] = (gv * Qwen4SharedSigmoid()(gv)) * uv;
          }
        }
        """

    private static let singleDedupRouteSource = """
        const uint b_idx = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = b_idx * 32u + lane;
        uint eid = 0u;
        threadgroup atomic_uint tg_mask[256];
        threadgroup atomic_uint tg_ranks[256];
        threadgroup uint sg_totals[4];

        atomic_store_explicit(&tg_mask[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_mask[tid + 128u], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_ranks[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_ranks[tid + 128u], 0u, memory_order_relaxed);

        {
          float v0[4];
          float v1[4];
          const device T* in = logits + size_t(b_idx) * 256u;
          for (int i = 0; i < 4; ++i) {
            v0[i] = float(in[int(lane) * 4 + i]);
            v1[i] = float(in[(32 + int(lane)) * 4 + i]);
          }
          float m0 = -metal::numeric_limits<float>::max();
          float m1 = -metal::numeric_limits<float>::max();
          for (int i = 0; i < 4; ++i) {
            m0 = (m0 < v0[i]) ? v0[i] : m0;
            m1 = (m1 < v1[i]) ? v1[i] : m1;
          }
          m0 = simd_max(m0);
          m1 = simd_max(m1);
          const float maxval = simd_max(
              lane == 0 ? m0 : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
          float n0 = 0.0f;
          float n1 = 0.0f;
          for (int i = 0; i < 4; ++i) {
            float e0 = metal::fast::exp(v0[i] - maxval);
            v0[i] = e0;
            n0 += e0;
            float e1 = metal::fast::exp(v1[i] - maxval);
            v1[i] = e1;
            n1 += e1;
          }
          n0 = simd_sum(n0);
          n1 = simd_sum(n1);
          const float normalizer = 1.0f / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));
          uint keys[8];
          for (int i = 0; i < 4; ++i) {
            const float p0 = float(bfloat(v0[i] * normalizer));
            const float p1 = float(bfloat(v1[i] * normalizer));
            keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
            keys[4 + i] = (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
          }
          uint own = 0u;
          for (int rank = 0; rank < 8; ++rank) {
            uint best = 0u;
            for (int j = 0; j < 8; ++j) { best = max(best, keys[j]); }
            const uint winner = simd_max(best);
            for (int j = 0; j < 8; ++j) { if (keys[j] == winner) keys[j] = 0u; }
            if (int(lane) == 7 - rank) own = winner - 1u;
          }
          const float prob = as_type<float>(own & 0xFFFF0000u);
          bfloat denominator = bfloat(0.0f);
          for (int output = 0; output < 8; ++output) {
            denominator = bfloat(float(denominator) + simd_shuffle(prob, ushort(output)));
          }
          if (lane < 8u) {
            eid = own & 0xFFFFu;
            ids_out[b_idx * 8u + lane] = eid;
            scores_out[b_idx * 8u + lane] = bfloat(prob / float(denominator));
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Keep the winning ID in its owning lane. After the clear, each
        // token owns one bit and one rank nibble per selected expert.
        if (lane < 8u) {
          atomic_fetch_or_explicit(&tg_mask[eid], 1u << b_idx, memory_order_relaxed);
          atomic_fetch_or_explicit(&tg_ranks[eid], lane << (4u * b_idx), memory_order_relaxed);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Only after all ORs finish, scan adjacent pairs in expert order.
        // Barriers separate the group totals, their bases and the scatter.
        const uint e0 = tid * 2u;
        const uint e1 = e0 + 1u;
        const uint m0 = atomic_load_explicit(&tg_mask[e0], memory_order_relaxed);
        const uint m1 = atomic_load_explicit(&tg_mask[e1], memory_order_relaxed);
        const uint h0 = m0 != 0u ? 1u : 0u;
        const uint h1 = m1 != 0u ? 1u : 0u;
        const uint h = h0 + h1;
        const uint local_off = simd_prefix_exclusive_sum(h);
        if (lane == 31u) {
          sg_totals[b_idx] = local_off + h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b_idx == 0u) {
          const uint sg_c = lane < 4u ? sg_totals[lane] : 0u;
          const uint sg_base = simd_prefix_exclusive_sum(sg_c);
          if (lane < 4u) { sg_totals[lane] = sg_base; }
          if (lane == 3u) { u_count[0] = sg_base + sg_c; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint base_idx = sg_totals[b_idx] + local_off;
        if (h0 != 0u) {
          u_info[base_idx] = e0 | (m0 << 8u);
          u_ranks[base_idx] = atomic_load_explicit(&tg_ranks[e0], memory_order_relaxed);
        }
        if (h1 != 0u) {
          const uint out1 = base_idx + h0;
          u_info[out1] = e1 | (m1 << 8u);
          u_ranks[out1] = atomic_load_explicit(&tg_ranks[e1], memory_order_relaxed);
        }
        """

    private static let singleDedupFrontSource = """
        const uint tile = threadgroup_position_in_grid.z;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        if (tile < 128u) {
          const uint out_row = tile * 4u + sg;
          const device uint8_t* g8 = (const device uint8_t*)w_g + size_t(out_row) * 2048u + size_t(lane) * 8u;
          const device uint8_t* u8 = (const device uint8_t*)w_u + size_t(out_row) * 2048u + size_t(lane) * 8u;
          const int gi = int(out_row) * 16 + int(lane >> 4);
          float gate[4] = {}; float up[4] = {};
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 2048; k += 256) {
            const int q = gi + (k >> 7);
            const uint2 gw = uint2(*(const device packed_uint2*)(g8 + k));
            const uint2 uw = uint2(*(const device packed_uint2*)(u8 + k));
            const half4 glo = half4(as_type<uchar4>(gw.x)), ghi = half4(as_type<uchar4>(gw.y));
            const half4 ulo = half4(as_type<uchar4>(uw.x)), uhi = half4(as_type<uchar4>(uw.y));
            const float gs = float(s_g[q]), gb = float(b_g[q]), us = float(s_u[q]), ub = float(b_u[q]);
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 4; ++t) {
              step_shared8_1row<T>(
                  x + size_t(t) * 2048u + size_t(k) + size_t(lane) * 8u,
                  glo, ghi, ulo, uhi, gs, gb, us, ub, gate[t], up[t]);
            }
          }
          float flat[8] = {};
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < 4; ++t) { flat[t] = gate[t]; flat[4 + t] = up[t]; }
          const float s = qwen4_lane_sum<8>(flat, lane);
          const float uv_f = simd_shuffle_down(s, ushort(4));
          if (lane < 4u) {
            const T gv = T(s), uv = T(uv_f);
            y[size_t(lane) * 512u + out_row] = (gv * Qwen4SharedSigmoid()(gv)) * uv;
          }
          return;
        }
        if (tile == 128u) {
          if (sg != 0u) { return; }
          float acc[4] = {};
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 2048; k += 128) {
            const uint word = w_l[(k >> 2) + int(lane)];
            const int q = (k >> 6) + int(lane >> 4);
            const float sc = float(s_l[q]), bs = float(b_l[q]);
            const half4 w4 = half4(as_type<uchar4>(word));
            #pragma clang loop unroll(disable)
            for (int t = 0; t < 4; ++t) {
              const device T* xp = x + size_t(t) * 2048u + size_t(k) + size_t(lane) * 4u;
              const float4 vx = float4(as_type<vec<T, 4>>(ushort4(*(const device packed_ushort4*)xp)));
              float sum = 0.0f; sum += vx[0]; sum += vx[1]; sum += vx[2]; sum += vx[3];
              float accum = 0.0f;
              accum += vx[0] * float(w4[0]); accum += vx[1] * float(w4[1]);
              accum += vx[2] * float(w4[2]); accum += vx[3] * float(w4[3]);
              acc[t] += sc * accum + sum * bs;
            }
          }
          const float val = qwen4_lane_sum<4>(acc, lane);
          if (lane < 4u) { yl[lane] = T(val); }
          return;
        }
        const uint t_idx = tile - 129u, u = t_idx >> 7;
        // Only the compact prefix was written by the route dispatch.
        if (u >= u_count[0]) { return; }
        const uint out_row = (t_idx & 127u) * 4u + sg;
        const uint info = u_info[u], row_idx = (info & 0xFFu) * 1024u + out_row;
        const uint mask = (info >> 8u) & 15u;
        const uint ranks = u_ranks[u];
        // One SIMD group owns (expert, channel). Each token appears at
        // most once per expert. All lanes take the same token branches.
        float gate[4] = {}, up[4] = {};
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 2048; k += 512) {
          const device uint8_t* g8 = (const device uint8_t*)w_r
              + size_t(row_idx) * 1024u + size_t(lane) * 8u + size_t(k >> 1);
          const size_t q = size_t(row_idx) * 32u + size_t(lane >> 2) + size_t(k >> 6);
          const uint2 gw = uint2(*(const device packed_uint2*)(g8));
          const uint2 uw = uint2(*(const device packed_uint2*)(g8 + 512u * 1024u));
          const T gs = s_r[q], gb = b_r[q], us = s_r[q + 512u * 32u], ub = b_r[q + 512u * 32u];
          const size_t xl = size_t(k) + size_t(lane) * 16u;
          _Pragma("clang loop unroll(full)")
          for (uint t = 0; t < 4u; ++t) {
            if (mask & (1u << t)) {
              step_routed4_1row<T>(x + size_t(t) * 2048u + xl, gw, uw, gs, gb, us, ub, gate[t], up[t]);
            }
          }
        }
        float flat[8] = {gate[0], gate[1], gate[2], gate[3], up[0], up[1], up[2], up[3]};
        const float s = qwen4_lane_sum<8>(flat, lane);
        const float uv_f = simd_shuffle_down(s, ushort(4));
        if (lane < 4u && (mask & (1u << lane))) {
          const uint slot = lane * 8u + ((ranks >> (4u * lane)) & 7u);
          const T gv = T(s), uv = T(uv_f);
          yr[size_t(slot) * 512u + out_row] = (gv * Qwen4SharedSigmoid()(gv)) * uv;
        }
        """

    private static let lanesSource = """
        constexpr int BITS = 8, GS = 128, BITS2 = 8, GS2 = 64, BITS_R = 4, GS_R = 64;
        constexpr int K_SIZE = 2048, N_SIZE = 512, N2_SIZE = 1, I_SIZE = 512, TOPK = 8;
        constexpr bool EARLY_RANKS = true;
        constexpr int N_TILES = N_SIZE / 4, R_TILES = I_SIZE / 4;
        threadgroup T split_up[4];
        const uint n_tile = threadgroup_position_in_grid.z;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device T* x_row = x + int(b_idx) * K_SIZE;
        if (int(n_tile) < N_TILES) {
            const int out_row = int(n_tile) * 4;
            float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (sg == 0) {
              qwen4_qmv_rows<T, BITS, GS, PPT, K_SIZE, N_SIZE>(
                  x_row, w_g, s_g, b_g, out_row, lane, gate);
            } else {
              qwen4_qmv_rows<T, BITS, GS, PPT, K_SIZE, N_SIZE>(
                  x_row, w_u, s_u, b_u, out_row, lane, up);
            }
            // Each SIMD group reduces its own four rows before the barrier;
            // lane r then carries row r: sigmoid and product for a gate
            // row, the exchange for an up row.
            T value = T(0);
            #pragma clang loop unroll(full)
            for (int row = 0; row < 4; ++row) {
              const T reduced = T(simd_sum(sg == 0 ? gate[row] : up[row]));
              if (int(lane) == row) { value = reduced; }
            }
            if (lane < 4) {
              if (sg == 0) {
                const T s = Qwen4SharedSigmoid()(value);
                value = value * s;
              } else {
                split_up[lane] = value;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0 && lane < 4) {
              y[int(b_idx) * N_SIZE + out_row + int(lane)] = value * split_up[lane];
            }
        } else if (int(n_tile) == N_TILES) {
            if (sg != 0) { return; }
            float logit[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            qwen4_qmv_rows<T, BITS2, GS2, PPT2, K_SIZE, N2_SIZE>(
                x_row, w_l, s_l, b_l, 0, lane, logit);
            const float r = simd_sum(logit[0]);
            if (lane == 0) { yl[int(b_idx)] = T(r); }
        } else {
            const int t = int(n_tile) - N_TILES - 1;
            // Launch order: BAND row tiles of every slot, then the next BAND.
            const int in_band = t % (BAND * TOPK);
            const int k = in_band / BAND;
            const int out_row = (t / (BAND * TOPK) * BAND + in_band % BAND) * 4;
            const int slot = int(b_idx) * TOPK + k;
            /*EXPERT*/
            constexpr size_t row_w = size_t(K_SIZE * BITS_R / 8);
            constexpr size_t row_g = size_t(K_SIZE / GS_R);
            constexpr size_t expert_rows = size_t(2 * I_SIZE);
            const device uint32_t* we = (const device uint32_t*)(
                (const device uint8_t*)w_r + size_t(expert) * expert_rows * row_w);
            const device T* se = s_r + size_t(expert) * expert_rows * row_g;
            const device T* be = b_r + size_t(expert) * expert_rows * row_g;
            float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            /*ROUTED_QMV*/
            // Each SIMD group reduces its own four rows before the barrier;
            // lane r then carries row r: sigmoid and product for a gate
            // row, the exchange for an up row.
            T value = T(0);
            #pragma clang loop unroll(full)
            for (int row = 0; row < 4; ++row) {
              const T reduced = T(simd_sum(sg == 0 ? gate[row] : up[row]));
              if (int(lane) == row) { value = reduced; }
            }
            if (lane < 4) {
              if (sg == 0) {
                const T s = Qwen4SharedSigmoid()(value);
                value = value * s;
              } else {
                split_up[lane] = value;
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0 && lane < 4) {
              yr[size_t(slot) * I_SIZE + out_row + int(lane)] = value * split_up[lane];
            }
        }
        """

    // One-group route. Rank information is distributed over output lanes.
    private static let scalarLaneRoute = """
        // MLX's block_softmax_precise of the 256-wide row runs on 64
        // threads (two SIMD groups, four values a thread). Each SIMD group
        // here plays both: lane l holds thread l's values (v0) and thread
        // 32 + l's (v1), so every simd_max / simd_sum sees MLX's values in
        // its lane order, and the two partials meet in lanes 0 and 1 as in
        // MLX's threadgroup step. No barrier, no threadgroup memory.
        uint expert = 0u;
        {
          float v0[4];
          float v1[4];
          const device T* in = logits + size_t(b_idx) * 256;
          for (int i = 0; i < 4; i++) {
            v0[i] = float(in[int(lane) * 4 + i]);
            v1[i] = float(in[(32 + int(lane)) * 4 + i]);
          }
          float m0 = -metal::numeric_limits<float>::max();
          float m1 = -metal::numeric_limits<float>::max();
          for (int i = 0; i < 4; i++) {
            m0 = (m0 < v0[i]) ? v0[i] : m0;
            m1 = (m1 < v1[i]) ? v1[i] : m1;
          }
          m0 = simd_max(m0);
          m1 = simd_max(m1);
          const float maxval = simd_max(
              lane == 0 ? m0 : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
          float n0 = 0;
          float n1 = 0;
          for (int i = 0; i < 4; i++) {
            float e0 = metal::fast::exp(v0[i] - maxval);
            v0[i] = e0;
            n0 += e0;
            float e1 = metal::fast::exp(v1[i] - maxval);
            v1[i] = e1;
            n1 += e1;
          }
          n0 = simd_sum(n0);
          n1 = simd_sum(n1);
          const float normalizer = 1 / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));
          // Packed keys (see the fused router): probability bits with the
          // expert index, plus one; one simd_max a rank.
          uint keys[8];
          for (int i = 0; i < 4; i++) {
            const float p0 = float(bfloat(v0[i] * normalizer));
            const float p1 = float(bfloat(v1[i] * normalizer));
            keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
            keys[4 + i] = (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
          }
          // Only tile zero needs all eight results. Keep each rank in its
          // final output lane, retaining a single scalar for the local expert.
          uint own = 0u;
          const int ranks = 8 - k;
          for (int rank = 0; rank < ranks; ++rank) {
            uint best = 0u;
            for (int j=0; j<8; ++j) { best = max(best, keys[j]); }
            const uint winner = simd_max(best);
            for (int j=0; j<8; ++j) { if (keys[j] == winner) keys[j] = 0u; }
            if (int(lane) == 7 - rank) own = winner - 1u;
            if (rank == ranks - 1) expert = (winner - 1u) & 0xFFFFu;
          }
          if (t == 0 && sg == 0) {
            const float prob = as_type<float>(own & 0xFFFF0000u);
            bfloat denominator = bfloat(0.0f);
            for (int output=0; output<8; ++output) {
              denominator = bfloat(float(denominator) + simd_shuffle(prob, ushort(output)));
            }
            if (lane < 8) {
              ids_out[int(b_idx) * 8 + int(lane)] = own & 0xFFFFu;
              scores_out[int(b_idx) * 8 + int(lane)] = bfloat(prob / float(denominator));
            }
          }
        }
        """

    private static let lanesRouteSource = """
        // MLX's block_softmax_precise of the 256-wide row runs on 64
        // threads (two SIMD groups, four values a thread). Each SIMD group
        // here plays both: lane l holds thread l's values (v0) and thread
        // 32 + l's (v1), so every simd_max / simd_sum sees MLX's values in
        // its lane order, and the two partials meet in lanes 0 and 1 as in
        // MLX's threadgroup step. No barrier, no threadgroup memory.
        uint route_ids[8];
        bfloat route_scores[8];
        {
          float v0[4];
          float v1[4];
          const device T* in = logits + size_t(b_idx) * 256;
          for (int i = 0; i < 4; i++) {
            v0[i] = float(in[int(lane) * 4 + i]);
            v1[i] = float(in[(32 + int(lane)) * 4 + i]);
          }
          float m0 = -metal::numeric_limits<float>::max();
          float m1 = -metal::numeric_limits<float>::max();
          for (int i = 0; i < 4; i++) {
            m0 = (m0 < v0[i]) ? v0[i] : m0;
            m1 = (m1 < v1[i]) ? v1[i] : m1;
          }
          m0 = simd_max(m0);
          m1 = simd_max(m1);
          const float maxval = simd_max(
              lane == 0 ? m0 : (lane == 1 ? m1 : -metal::numeric_limits<float>::infinity()));
          float n0 = 0;
          float n1 = 0;
          for (int i = 0; i < 4; i++) {
            float e0 = metal::fast::exp(v0[i] - maxval);
            v0[i] = e0;
            n0 += e0;
            float e1 = metal::fast::exp(v1[i] - maxval);
            v1[i] = e1;
            n1 += e1;
          }
          n0 = simd_sum(n0);
          n1 = simd_sum(n1);
          const float normalizer = 1 / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));
          // Packed keys (see the fused router): probability bits with the
          // expert index, plus one; one simd_max a rank.
          uint keys[8];
          for (int i = 0; i < 4; i++) {
            const float p0 = float(bfloat(v0[i] * normalizer));
            const float p1 = float(bfloat(v1[i] * normalizer));
            keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
            keys[4 + i] = (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
          }
          float merged_probabilities[8];
          int merged_indices[8];
          // Slot k's expert is rank 7 - k (`route_ids` is the reversed rank
          // order), so a routed SIMD group stops after that rank
          // (EARLY_RANKS); the first slot's, which writes the row's ids and
          // scores, runs all eight. The same keys and steps either way.
          const int ranks = EARLY_RANKS ? 8 - k : 8;
          for (int rank = 0; rank < ranks; ++rank) {
            uint best = 0u;
            for (int j = 0; j < 8; ++j) {
              best = keys[j] > best ? keys[j] : best;
            }
            const uint winner = simd_max(best);
            const uint w = winner - 1u;
            merged_probabilities[rank] = as_type<float>(w & 0xFFFF0000u);
            merged_indices[rank] = int(w & 0xFFFFu);
            for (int j = 0; j < 8; ++j) {
              if (keys[j] == winner) { keys[j] = 0u; }
            }
          }
          if (ranks == 8) {
            bfloat rounded_denominator = bfloat(0.0f);
            for (int output = 0; output < 8; ++output) {
              rounded_denominator = bfloat(
                  float(rounded_denominator) + merged_probabilities[8 - 1 - output]);
            }
            for (int output = 0; output < 8; ++output) {
              int source = 8 - 1 - output;
              route_ids[output] = uint(merged_indices[source]);
              route_scores[output] = bfloat(
                  merged_probabilities[source] / float(rounded_denominator));
            }
          } else {
            route_ids[k] = uint(merged_indices[8 - 1 - k]);
          }
        }
        const uint expert = route_ids[k];
        if (t == 0 && sg == 0 && lane < 8) {
          for (int output = 0; output < 8; ++output) {
            if (int(lane) == output) {
              ids_out[int(b_idx) * 8 + output] = route_ids[output];
              scores_out[int(b_idx) * 8 + output] = route_scores[output];
            }
          }
        }
        """

    // The row loops of `Qwen4ExpAffineQMV`'s front for 4- and 8-bit banks.
    private static let lanesHeader = Qwen4ExpMagicDecode.define + """
        using namespace metal;

        template <int bits>
        inline constexpr short qmv_pack_factor() {
            return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
        }

        template <int bits>
        inline constexpr short qmv_bytes_per_pack() {
            constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
            return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
        }

        template <typename T, int N, int bits>
        inline float qmv_load_vector(const device T* x, thread float* xt) {
            float sum = 0.0f;
            if (bits == 4) {
                for (int i = 0; i < N; i += 4) {
                    sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                    xt[i] = x[i];
                    xt[i + 1] = x[i + 1] / 16.0f;
                    xt[i + 2] = x[i + 2] / 256.0f;
                    xt[i + 3] = x[i + 3] / 4096.0f;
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
        inline float qmv_qdot(
            const device uint8_t* w,
            const thread float* xt,
            float scale,
            float bias,
            float sum) {
            float accum = 0.0f;
            if (bits == 4) {
                const device uint16_t* ws = (const device uint16_t*)w;
                for (int i = 0; i < N / 4; ++i) {
        #if QWEN4_MAGIC_DECODE
                    accum +=
                        (xt[4 * i] * qwen4_magic_u(uint(ws[i]) & 0x000fu)
                         + xt[4 * i + 1] * qwen4_magic_u(uint(ws[i]) & 0x00f0u)
                         + xt[4 * i + 2] * qwen4_magic_u(uint(ws[i]) & 0x0f00u)
                         + xt[4 * i + 3] * qwen4_magic_u(uint(ws[i]) & 0xf000u));
        #else
                    accum +=
                        (xt[4 * i] * (ws[i] & 0x000f)
                         + xt[4 * i + 1] * (ws[i] & 0x00f0)
                         + xt[4 * i + 2] * (ws[i] & 0x0f00)
                         + xt[4 * i + 3] * (ws[i] & 0xf000));
        #endif
                }
            } else if (bits == 8) {
                for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
            }
            return scale * accum + sum * bias;
        }

        struct Qwen4SharedSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };

        template <typename T, int BITS, int GS, int PPT, int K, int N>
        inline void qwen4_qmv_rows(
            const device T* x_row, const device uint32_t* w, const device T* scales,
            const device T* biases, int out_row, uint lane, thread float* result) {
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int SCALE_STEP = GS / VPT;
          int in_vec_size_w = K * BP / PF;
          int in_vec_size_g = K / GS;
          const device uint8_t* ws = (const device uint8_t*)w
              + out_row * in_vec_size_w + int(lane) * PPT * BP;
          auto sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          auto bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          const device T* xp = x_row + int(lane) * VPT;
          float xv[VPT];
          int k = 0;
          for (; k + BLOCK <= K; k += BLOCK) {
            float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
            for (int row = 0; row < 4; ++row) {
              if (out_row + row >= N) break;
              result[row] += qmv_qdot<VPT, BITS>(
                  ws + row * in_vec_size_w, xv,
                  float(sc[row * in_vec_size_g]), float(bs[row * in_vec_size_g]), sum);
            }
            ws += BLOCK * BP / PF;
            sc += BLOCK / GS;
            bs += BLOCK / GS;
            xp += BLOCK;
          }
        }

        template <typename T, int N, int bits>
        inline float stock_load_vector(const device T* x, thread float* xt) {
          float sum = 0.0f;
          if (bits == 4) {
            for (int i = 0; i < N; i += 4) {
              sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
              xt[i] = x[i];
              xt[i + 1] = x[i + 1] / 16.0f;
              xt[i + 2] = x[i + 2] / 256.0f;
              xt[i + 3] = x[i + 3] / 4096.0f;
            }
          } else if (bits == 8) {
            for (int i = 0; i < N; i++) {
              sum += x[i];
              xt[i] = x[i];
            }
          }
          return sum;
        }

        template <typename T, int BITS, int GS, int K, int N>
        inline void stock_qmv_fast_rows(
            const device T* x_row, const device uint32_t* w, const device T* scales,
            const device T* biases, int out_row, uint lane, thread float* result) {
          constexpr int PPT = 2;
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int SCALE_STEP = GS / VPT;
          const int in_vec_size_w = K * BP / PF;
          const int in_vec_size_g = K / GS;
          const device uint8_t* ws = (const device uint8_t*)w
              + out_row * in_vec_size_w + int(lane) * PPT * BP;
          const device T* sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          const device T* bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          const device T* xp = x_row + int(lane) * VPT;
          float xv[VPT];
          for (int k = 0; k < K; k += BLOCK) {
            float sum = stock_load_vector<T, VPT, BITS>(xp, xv);
            for (int row = 0; row < 4; row++) {
              const device uint8_t* wl = ws + row * in_vec_size_w;
              float s = sc[row * in_vec_size_g];
              float b = bs[row * in_vec_size_g];
              result[row] += qmv_qdot<VPT, BITS>(wl, xv, s, b, sum);
            }
            ws += BLOCK * BP / PF;
            sc += BLOCK / GS;
            bs += BLOCK / GS;
            xp += BLOCK;
          }
        }

        template <typename T, int BITS, int GS, int K, int N>
        inline void stock_qmv_fast_rows_sums(
            const device T* x_row, const device float* sums_row,
            const device uint32_t* w, const device T* scales,
            const device T* biases, int out_row, uint lane, thread float* result) {
          constexpr int PPT = 2;
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int SCALE_STEP = GS / VPT;
          const int in_vec_size_w = K * BP / PF;
          const int in_vec_size_g = K / GS;
          const device uint8_t* ws = (const device uint8_t*)w
              + out_row * in_vec_size_w + int(lane) * PPT * BP;
          const device T* sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          const device T* bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          const device T* xp = x_row + int(lane) * VPT;
          float xv[VPT];
          for (int k = 0, kb = 0; k < K; k += BLOCK, ++kb) {
            const float sum = sums_row[kb * 32 + int(lane)];
            for (int i = 0; i < VPT; i += 4) {
              xv[i] = xp[i];
              xv[i + 1] = xp[i + 1] / 16.0f;
              xv[i + 2] = xp[i + 2] / 256.0f;
              xv[i + 3] = xp[i + 3] / 4096.0f;
            }
            for (int row = 0; row < 4; row++) {
              const device uint8_t* wl = ws + row * in_vec_size_w;
              float s = sc[row * in_vec_size_g];
              float b = bs[row * in_vec_size_g];
              result[row] += qmv_qdot<VPT, BITS>(wl, xv, s, b, sum);
            }
            ws += BLOCK * BP / PF;
            sc += BLOCK / GS;
            bs += BLOCK / GS;
            xp += BLOCK;
          }
        }

        template <typename T, int BITS, int GS, int K, int N>
        inline void stock_qmv_fast_rows_prepped(
            const device float* sums_row, const device float* prep_row,
            const device uint32_t* w, const device T* scales,
            const device T* biases, int out_row, uint lane, thread float* result) {
          constexpr int PPT = 2;
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int SCALE_STEP = GS / VPT;
          const int in_vec_size_w = K * BP / PF;
          const int in_vec_size_g = K / GS;
          const device uint8_t* ws = (const device uint8_t*)w
              + out_row * in_vec_size_w + int(lane) * PPT * BP;
          const device T* sc = scales + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          const device T* bs = biases + out_row * in_vec_size_g + int(lane) / SCALE_STEP;
          float xv[VPT];
          for (int k = 0, kb = 0; k < K; k += BLOCK, ++kb) {
            const int slot = kb * 32 + int(lane);
            const float sum = sums_row[slot];
            const device float* pv = prep_row + slot * VPT;
            #pragma clang loop unroll(full)
            for (int i = 0; i < VPT; ++i) { xv[i] = pv[i]; }
            for (int row = 0; row < 4; row++) {
              const device uint8_t* wl = ws + row * in_vec_size_w;
              float s = sc[row * in_vec_size_g];
              float b = bs[row * in_vec_size_g];
              result[row] += qmv_qdot<VPT, BITS>(wl, xv, s, b, sum);
            }
            ws += BLOCK * BP / PF;
            sc += BLOCK / GS;
            bs += BLOCK / GS;
          }
        }
        """
}
