// Copyright © 2026 Eigen Labs.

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
    static let sharedRowsEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_EXPERT_FRONT_SHARED")

    enum ActivationPrep {
        case none, sums, prepared
    }

    /// `routeOnce`: the ids come from their own launch (the separate front);
    /// else every routed threadgroup recomputes them (the folded front).
    func laneProducts(
        _ x: MLXArray, routeOnce: Bool, activationPrep: ActivationPrep = .none,
        sharedRows: Bool = false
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
                activationPrep: activationPrep, sharedRows: sharedRows)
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
    /// 9 MB a token, after the first. In bands of eight tiles the readers of one
    /// expert run beside each other and share its cache lines. Only the order
    /// of the threadgroups changes; each computes what it did.
    /// `DARKBLOOM_QWEN4_EXPERT_FRONT_BAND=128` restores the slot order.
    static let band: Int = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXPERT_FRONT_BAND"].flatMap { Int($0) }
        return raw.flatMap { [1, 2, 4, 8, 16, 32, 64, 128].contains($0) ? $0 : nil } ?? 8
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

    /// `select`: the ids `[rows, 8]`, or the router logits `[rows, 256]`.
    private static func lanes(
        _ x: MLXArray, _ gate: Packed, _ up: Packed, _ gateLogit: Packed, _ routed: Packed,
        select: MLXArray, routes: Bool, activationPrep: ActivationPrep = .none,
        sharedRows: Bool = false
    ) -> [MLXArray] {
        let rows = x.dim(1)
        let joined: Bool = routes && oneGroup
        var inputs: [MLXArray] = [
            x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
            gateLogit.weight, gateLogit.scales, gateLogit.biases,
            routed.weight, routed.scales, routed.biases, select,
        ]
        // Typed steps: as one expression this is too much for the type checker.
        let kernel: MLXFast.MLXFastKernel
        var extraTemplate: [(String, any KernelTemplateArg)] = []
        if joined, sharedRows {
            kernel = oneGroupSharedKernel
            extraTemplate = [("ROWS", rows)]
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
        // Tiles of 2 rows by one SIMD group, or of 4 rows by two.
        let tiles: Int = joined ? 256 : 128
        let groups: Int = joined ? 1 : 2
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
            ] + extraTemplate,
            grid: (32, groups * rows, depth), threadGroup: (32, groups, 1),
            outputShapes: shapes, outputDTypes: types)
    }

    /// The joint front routes with `scalarLaneRoute` (gunjoh001 `27e16b69`), as
    /// the one-group front of single windows does. The bit comparison at load
    /// decides as before. `DARKBLOOM_QWEN4_PAIR_SCALAR_ROUTE=0` keeps
    /// `lanesRouteSource`.
    private static let pairScalarRoute =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_PAIR_SCALAR_ROUTE")

    /// The one-group front over two windows of four rows: eight rows side by
    /// side in the same bands, so that the readers of one expert run beside
    /// each other across both windows. Only the row's input and logits pointers
    /// know the two windows. Inputs `x, x2`, the banks, `logits, logits2`;
    /// outputs as `lanes` gives them for eight rows.
    static func pairedWindowsLaunch() -> MLXFast.MLXFastKernel.Launch? {
        let row = "const device T* x_row = x + int(b_idx) * K_SIZE;"
        let select = "const device T* in = logits + size_t(b_idx) * 256;"
        let baseSrc = oneGroupKernelSpec.source
        let routeSource = pairScalarRoute ? scalarLaneRoute : lanesRouteSource
        guard lanesEnabled, bandFolded, oneGroup,
            baseSrc.components(separatedBy: row).count == 2,
            routeSource.components(separatedBy: select).count == 2
        else { return nil }
        let route = routeSource.replacingOccurrences(
            of: select,
            with: "const device T* in = (b_idx < 4u ? logits : logits2) + size_t(b_idx % 4u) * 256;")
        let text = baseSrc
            .replacingOccurrences(
                of: row, with: "const device T* x_row = (b_idx < 4u ? x : x2) + int(b_idx % 4u) * K_SIZE;")
            .replacingOccurrences(of: "/*EXPERT*/", with: route)
            .replacingOccurrences(of: "/*ROUTED_PAIR*/", with: stockRoutedPairSource)
        guard !text.contains("/*") else { return nil }
        let names = ["x", "x2"] + lanesInputs.dropFirst() + ["logits", "logits2"]
        let kernel = MLXFast.metalKernel(
            name: "qwen4_moe_front_paired_windows", inputNames: names,
            outputNames: ["y", "yl", "yr", "ids_out", "scores_out"], source: text,
            header: oneGroupKernelSpec.header, ensureRowContiguous: true)
        let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 512, bits: 8)
        let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("BAND", band), ("PPT", packs), ("PPT2", logitPacks)],
            grid: (32, 8, 256 + 1 + 8 * 256), threadGroup: (32, 1, 1),
            outputShapes: [[1, 8, 512], [1, 8, 1], [64, 512], [8, 8], [8, 8]],
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .uint32, .bfloat16])
    }

    /// Paired-window shared-expert front: shares `sharedExpert.{gate, up}` and
    /// `sharedExpertGate` across `groupRows` (`4` or `8`) rows per TG (`n_tile <= 256`),
    /// optionally taking precomputed `idx [8, 8]` instead of sorting 16,384 times.
    static func pairedWindowsSharedLaunch(groupRows: Int, indexed: Bool) -> MLXFast.MLXFastKernel.Launch? {
        guard lanesEnabled, bandFolded, oneGroup, groupRows == 4 || groupRows == 8 else { return nil }
        let routeSource = pairScalarRoute ? scalarLaneRoute : lanesRouteSource
        let select = "const device T* in = logits + size_t(b_idx) * 256;"
        guard routeSource.components(separatedBy: select).count == 2 else { return nil }
        let expertBlock = indexed
            ? "const uint expert = idx[slot];"
            : routeSource.replacingOccurrences(
                of: select,
                with: "const device T* in = (b_idx < 4u ? logits : logits2) + size_t(b_idx % 4u) * 256;")
        let text = oneGroupPairedSharedSource
            .replacingOccurrences(of: "/*EXPERT*/", with: expertBlock)
            .replacingOccurrences(of: "/*ROUTED_PAIR*/", with: stockRoutedPairSource)
        guard !text.contains("/*") else { return nil }
        let names = ["x", "x2"] + lanesInputs.dropFirst() + (indexed ? ["idx"] : ["logits", "logits2"])
        let outNames = indexed ? ["y", "yl", "yr"] : ["y", "yl", "yr", "ids_out", "scores_out"]
        let kernel = MLXFast.metalKernel(
            name: "qwen4_moe_front_paired_g\(groupRows)\(indexed ? "_idx" : "")",
            inputNames: names, outputNames: outNames, source: text,
            header: oneGroupKernelSpec.header, ensureRowContiguous: true)
        let packs = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 512, bits: 8)
        let logitPacks = Qwen4ExpAffineQMV.packsPerThread(inputDim: 2048, outputDim: 1, bits: 8)
        var shapes: [[Int]] = [[1, 8, 512], [1, 8, 1], [64, 512]]
        var types: [DType] = [.bfloat16, .bfloat16, .bfloat16]
        if !indexed {
            shapes.append(contentsOf: [[8, 8], [8, 8]])
            types.append(contentsOf: [.uint32, .bfloat16])
        }
        return kernel.prepare(
            template: [
                ("T", DType.bfloat16), ("BAND", band), ("PPT", packs), ("PPT2", logitPacks),
                ("GROUP_ROWS", groupRows),
            ],
            grid: (32, 8, 256 + 1 + 8 * 256), threadGroup: (32, 1, 1),
            outputShapes: shapes, outputDTypes: types)
    }

    /// Computes `[8, 8]` `ids` and `scores` for two 4-row windows in 8 TGs once per layer.
    static func pairedRoute8Launch() -> MLXFast.MLXFastKernel.Launch? {
        guard lanesEnabled, bandFolded, oneGroup else { return nil }
        let kernel = MLXFast.metalKernel(
            name: "qwen4_moe_front_paired_route8",
            inputNames: ["logits", "logits2"], outputNames: ["ids_out", "scores_out"],
            source: pairedRoute8Source, header: lanesHeader, ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16)],
            grid: (32, 1, 8), threadGroup: (32, 1, 1),
            outputShapes: [[8, 8], [8, 8]], outputDTypes: [.uint32, .bfloat16])
    }

    /// `contractionMatches` for these kernels: the bank where a different
    /// contraction in the row loops would change the result. Eight equal
    /// synthetic experts, so that the routing form can select them.
    static func lanesContractionMatches(
        rows: Int, routeOnce: Bool, activationPrep: ActivationPrep = .none,
        sharedRows: Bool = false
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
            x, g, u, l, r, select: select, routes: !routeOnce, activationPrep: activationPrep,
            sharedRows: sharedRows)
        guard got.count >= 3 else { return false }
        return try matches([ref.swiglu, ref.gateLogit, ref.routed], Array(got.prefix(3)))
    }

    /// `lanesContractionMatches` for the launch over two windows: its eight
    /// rows against two four-row launches of the one-group front.
    static func pairedContractionMatches(_ launch: MLXFast.MLXFastKernel.Launch) throws -> Bool {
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
        for q in [g, u, l, r] { inputs += [q.weight, q.scales, q.biases] }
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
    private static let oneGroupSharedKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_one_group_shared",
        inputNames: lanesInputs + ["logits"],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: oneGroupSharedSource
            .replacingOccurrences(of: "/*EXPERT*/", with: scalarLaneRoute)
            .replacingOccurrences(of: "/*ROUTED_PAIR*/", with: stockRoutedPairSource),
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

    private static let oneGroupSharedSource = """
        constexpr int QR = 2;
        constexpr int BITS = 8, GS = 128, BITS2 = 8, GS2 = 64, BITS_R = 4, GS_R = 64;
        constexpr int K_SIZE = 2048, N_SIZE = 512, N2_SIZE = 1, I_SIZE = 512, TOPK = 8;
        constexpr bool EARLY_RANKS = true;
        constexpr int N_TILES = N_SIZE / QR;
        const uint n_tile = threadgroup_position_in_grid.z;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint sg = 0;
        const uint lane = thread_index_in_simdgroup;
        if (int(n_tile) < N_TILES) {
          if (b_idx != 0u) return;
          const int out_row = int(n_tile) * QR;
          float gate[ROWS][QR] = {};
          float up[ROWS][QR] = {};
          pair_rows_shared<T, BITS, GS, PPT, K_SIZE, QR, ROWS>(
              x, x, 0, w_g, s_g, b_g, w_u, s_u, b_u, out_row, lane, gate, up);
          _Pragma("clang loop unroll(full)")
          for (int t_row = 0; t_row < ROWS; ++t_row) {
            T g = T(0), u = T(0);
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < QR; ++r) {
              const T a = T(simd_sum(gate[t_row][r]));
              const T b = T(simd_sum(up[t_row][r]));
              if (int(lane) == r) { g = a; u = b; }
            }
            if (lane < QR) {
              const T sv = Qwen4SharedSigmoid()(g);
              const T v = g * sv;
              y[t_row * N_SIZE + out_row + int(lane)] = v * u;
            }
          }
        } else if (int(n_tile) == N_TILES) {
          if (b_idx != 0u) return;
          float logit[ROWS] = {};
          qwen4_qmv_row0_shared<T, BITS2, GS2, PPT2, K_SIZE, ROWS>(
              x, x, 0, w_l, s_l, b_l, lane, logit);
          _Pragma("clang loop unroll(full)")
          for (int t_row = 0; t_row < ROWS; ++t_row) {
            const float r = simd_sum(logit[t_row]);
            if (lane == 0) { yl[t_row] = T(r); }
          }
        } else {
          const device T* x_row = x + int(b_idx) * K_SIZE;
          float gate[QR] = {}; float up[QR] = {};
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

    private static let oneGroupPairedSharedSource = """
        constexpr int QR = 2;
        constexpr int BITS = 8, GS = 128, BITS2 = 8, GS2 = 64, BITS_R = 4, GS_R = 64;
        constexpr int K_SIZE = 2048, N_SIZE = 512, N2_SIZE = 1, I_SIZE = 512, TOPK = 8;
        constexpr bool EARLY_RANKS = true;
        constexpr int N_TILES = N_SIZE / QR;
        const uint n_tile = threadgroup_position_in_grid.z;
        const uint b_idx = threadgroup_position_in_grid.y;
        const uint sg = 0;
        const uint lane = thread_index_in_simdgroup;
        if (int(n_tile) < N_TILES) {
          constexpr uint GROUPS = 8u / uint(GROUP_ROWS);
          if (b_idx >= GROUPS) return;
          const int row_base = int(b_idx) * GROUP_ROWS;
          const int out_row = int(n_tile) * QR;
          float gate[GROUP_ROWS][QR] = {};
          float up[GROUP_ROWS][QR] = {};
          pair_rows_shared<T, BITS, GS, PPT, K_SIZE, QR, GROUP_ROWS>(
              x, x2, row_base, w_g, s_g, b_g, w_u, s_u, b_u, out_row, lane, gate, up);
          _Pragma("clang loop unroll(full)")
          for (int dt = 0; dt < GROUP_ROWS; ++dt) {
            T g = T(0), u = T(0);
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < QR; ++r) {
              const T a = T(simd_sum(gate[dt][r]));
              const T b = T(simd_sum(up[dt][r]));
              if (int(lane) == r) { g = a; u = b; }
            }
            if (lane < QR) {
              const T sv = Qwen4SharedSigmoid()(g);
              const T v = g * sv;
              y[(row_base + dt) * N_SIZE + out_row + int(lane)] = v * u;
            }
          }
        } else if (int(n_tile) == N_TILES) {
          constexpr uint GROUPS = 8u / uint(GROUP_ROWS);
          if (b_idx >= GROUPS) return;
          const int row_base = int(b_idx) * GROUP_ROWS;
          float logit[GROUP_ROWS] = {};
          qwen4_qmv_row0_shared<T, BITS2, GS2, PPT2, K_SIZE, GROUP_ROWS>(
              x, x2, row_base, w_l, s_l, b_l, lane, logit);
          _Pragma("clang loop unroll(full)")
          for (int dt = 0; dt < GROUP_ROWS; ++dt) {
            const float r = simd_sum(logit[dt]);
            if (lane == 0) { yl[row_base + dt] = T(r); }
          }
        } else {
          const device T* x_row = (b_idx < 4u ? x : x2) + int(b_idx % 4u) * K_SIZE;
          float gate[QR] = {}; float up[QR] = {};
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

    private static let pairedRoute8Source = """
        const uint b_idx = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        float v0[4];
        float v1[4];
        const device T* in = (b_idx < 4u ? logits : logits2) + size_t(b_idx % 4u) * 256u;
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
        const float normalizer = 1 / simd_sum(lane == 0 ? n0 : (lane == 1 ? n1 : 0.0f));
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
          ids_out[int(b_idx) * 8 + int(lane)] = own & 0xFFFFu;
          scores_out[int(b_idx) * 8 + int(lane)] = bfloat(prob / float(denominator));
        }
        """

    // `stock_qmv_fast_rows` for RR gate rows and RR up rows over one input.
    private static let pairHeader = """
        template <int N, int bits>
        inline float qmv_qdot_thread(
            const thread uint8_t* w,
            const thread float* xt,
            float scale,
            float bias,
            float sum) {
            float accum = 0.0f;
            if (bits == 4) {
                const thread uint16_t* ws = (const thread uint16_t*)w;
                for (int i = 0; i < N / 4; ++i) {
                    accum +=
                        (xt[4 * i] * (ws[i] & 0x000f)
                         + xt[4 * i + 1] * (ws[i] & 0x00f0)
                         + xt[4 * i + 2] * (ws[i] & 0x0f00)
                         + xt[4 * i + 3] * (ws[i] & 0xf000));
                }
            } else if (bits == 8) {
                for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
            }
            return scale * accum + sum * bias;
        }

        template <typename T, int BITS, int GS, int PPT, int K, int RR, int ROWS>
        inline void pair_rows_shared(
            const device T* x, const device T* x2, int row_base,
            const device uint32_t* wg, const device T* sg_, const device T* bg_,
            const device uint32_t* wu, const device T* su_, const device T* bu_,
            int out_row, uint lane,
            thread float (&gate)[ROWS][RR], thread float (&up)[ROWS][RR]) {
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int STEP = GS / VPT;
          constexpr int WB = K * BP / PF, WG = K / GS;
          const device uint8_t* g8 = (const device uint8_t*)wg + out_row * WB + int(lane) * PPT * BP;
          const device uint8_t* u8 = (const device uint8_t*)wu + out_row * WB + int(lane) * PPT * BP;
          const int gi = out_row * WG + int(lane) / STEP;
          for (int k = 0; k < K; k += BLOCK) {
            uint32_t gw[RR][PPT], uw[RR][PPT];
            float gs[RR], gb[RR], us[RR], ub[RR];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < RR; ++r) {
              const int o = r * WB + k / PF * BP, q = gi + r * WG + k / GS;
              const device uint32_t* gp = (const device uint32_t*)(g8 + o);
              const device uint32_t* up_p = (const device uint32_t*)(u8 + o);
              _Pragma("clang loop unroll(full)")
              for (int p = 0; p < PPT; ++p) {
                gw[r][p] = gp[p];
                uw[r][p] = up_p[p];
              }
              gs[r] = float(sg_[q]); gb[r] = float(bg_[q]);
              us[r] = float(su_[q]); ub[r] = float(bu_[q]);
            }
            _Pragma("clang loop unroll(full)")
            for (int dt = 0; dt < ROWS; ++dt) {
              const int row = row_base + dt;
              const device T* xp = ((row < 4 || x2 == nullptr) ? x : x2)
                  + ((row < 4 || x2 == nullptr) ? row : row - 4) * K + int(lane) * VPT + k;
              float xv[VPT];
              const float sum = stock_load_vector<T, VPT, BITS>(xp, xv);
              _Pragma("clang loop unroll(full)")
              for (int r = 0; r < RR; ++r) {
                gate[dt][r] += qmv_qdot_thread<VPT, BITS>(
                    (const thread uint8_t*)gw[r], xv, gs[r], gb[r], sum);
                up[dt][r] += qmv_qdot_thread<VPT, BITS>(
                    (const thread uint8_t*)uw[r], xv, us[r], ub[r], sum);
              }
            }
          }
        }

        template <typename T, int BITS, int GS, int PPT, int K, int ROWS>
        inline void qwen4_qmv_row0_shared(
            const device T* x, const device T* x2, int row_base,
            const device uint32_t* w, const device T* scales, const device T* biases,
            uint lane, thread float (&result)[ROWS]) {
          constexpr int PF = qmv_pack_factor<BITS>();
          constexpr int BP = qmv_bytes_per_pack<BITS>();
          constexpr int VPT = PF * PPT;
          constexpr int BLOCK = VPT * 32;
          constexpr int SCALE_STEP = GS / VPT;
          const device uint8_t* ws = (const device uint8_t*)w + int(lane) * PPT * BP;
          auto sc = scales + int(lane) / SCALE_STEP;
          auto bs = biases + int(lane) / SCALE_STEP;
          for (int k = 0; k < K; k += BLOCK) {
            uint32_t lw[PPT];
            const device uint32_t* wp = (const device uint32_t*)ws;
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < PPT; ++p) { lw[p] = wp[p]; }
            const float s = float(*sc);
            const float b = float(*bs);
            _Pragma("clang loop unroll(full)")
            for (int dt = 0; dt < ROWS; ++dt) {
              const int row = row_base + dt;
              const device T* xp = ((row < 4 || x2 == nullptr) ? x : x2)
                  + ((row < 4 || x2 == nullptr) ? row : row - 4) * K + int(lane) * VPT + k;
              float xv[VPT];
              const float sum = qmv_load_vector<T, VPT, BITS>(xp, xv);
              result[dt] += qmv_qdot_thread<VPT, BITS>(
                  (const thread uint8_t*)lw, xv, s, b, sum);
            }
            ws += BLOCK * BP / PF;
            sc += BLOCK / GS;
            bs += BLOCK / GS;
          }
        }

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
    private static let lanesHeader = """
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
                    accum +=
                        (xt[4 * i] * (ws[i] & 0x000f)
                         + xt[4 * i + 1] * (ws[i] & 0x00f0)
                         + xt[4 * i + 2] * (ws[i] & 0x0f00)
                         + xt[4 * i + 3] * (ws[i] & 0xf000));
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
