// Copyright © 2026 Eigen Labs / Darkbloom.
//
// A3B short windows. Both schedules use the original slots from any front.
// DARKBLOOM_QWEN4_MOE_PACKED_TAIL=0 keeps tryMoETail at every width.

import Foundation
import MLX
import MLXLMCommon

struct Qwen4ExpExpertTail {
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
    typealias Launch = MLXFast.MLXFastKernel.Launch
    private typealias Run = ([MLXArray]) -> [MLXArray]

    let shared: Packed
    let routed: Packed
    let rows: Int

    private enum Method: String {
        case parallel, split, parallelR2, splitR2, dedup4, dedup2, balanced4, parallelR2Shared
    }

    private struct Plan {
        let method: Method
        let compact: Launch?
        let launch: Launch
        let stream: StreamOrDevice
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Plan]()
    private static let enabled =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_PACKED_TAIL")
        && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_TAIL_LANE_COMBINE")
        && Qwen4ExpAffineQMV.tailParallelEnabled
    private static let sharedRowsEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_EXPERT_TAIL_SHARED")

    /// `DARKBLOOM_QWEN4_TAIL_PICK=splitR2` or `dedup4:4` (one width only).
    private static func pick(rows: Int) -> Method? {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_TAIL_PICK"] else { return nil }
        let parts = raw.split(separator: ":").map(String.init)
        guard let name = parts.first, parts.count < 2 || parts[1] == String(rows) else { return nil }
        return Method(rawValue: name)
    }

    private static var allowed: Bool {
        enabled && Qwen4ExpAffineQMV.isEnabled() && Qwen4ExpAffineQMV.tailParallelOverride == nil
            && Qwen4ExpAffineQMV.tailLaneCombineOverride == nil
    }

    private var validBanks: Bool {
        shared.bits == 8 && shared.groupSize == 128 && routed.bits == 4 && routed.groupSize == 64
            && shared.weight.dtype == .uint32 && shared.weight.shape == [2048, 128]
            && shared.scales.dtype == .bfloat16 && shared.biases.dtype == .bfloat16
            && shared.scales.shape == [2048, 4] && shared.biases.shape == shared.scales.shape
            && routed.weight.dtype == .uint32 && routed.weight.shape == [256, 2048, 64]
            && routed.scales.dtype == .bfloat16 && routed.biases.dtype == .bfloat16
            && routed.scales.shape == [256, 2048, 8] && routed.biases.shape == routed.scales.shape
    }

    func apply(_ xs: MLXArray, front: Qwen4ExpExpertFront.Output) -> MLXArray? {
        guard (2 ... 4).contains(rows), let plan = Self.lock.withLock({ Self.selected[rows] }),
            Self.allowed, plan.stream == .default,
            validBanks, xs.dtype == .bfloat16, xs.shape == [1, rows, 512],
            front.routed.dtype == .bfloat16, front.routed.shape == [rows * 8, 512],
            front.ids.dtype == .uint32, front.ids.shape == [rows, 8],
            front.scores.dtype == .bfloat16, front.scores.shape == [rows, 8],
            front.gateLogit.dtype == .bfloat16, front.gateLogit.shape == [1, rows, 1]
        else { return nil }
        return run(plan, xs, front.routed, front.ids, front.scores, front.gateLogit)
    }

    private func run(
        _ plan: Plan, _ xs: MLXArray, _ xr: MLXArray, _ ids: MLXArray,
        _ scores: MLXArray, _ gate: MLXArray
    ) -> MLXArray? {
        if plan.method == .dedup4 || plan.method == .dedup2 {
            guard let compact = plan.compact else { return nil }
            let c = compact([ids])
            guard c.count == 3 else { return nil }
            let down = plan.launch([
                xs, shared.weight, shared.scales, shared.biases, xr,
                c[0], c[1], c[2], routed.weight, routed.scales, routed.biases,
            ])
            guard down.count == 2 else { return nil }
            return Qwen4ExpMoEDecodeFolds.combine(
                routed: down[1], scores: scores, sharedGate: gate, shared: down[0],
                outputShape: [rows, 2048])
        }
        var inputs = [
            xs, shared.weight, shared.scales, shared.biases, xr, ids,
            routed.weight, routed.scales, routed.biases,
        ]
        if plan.method == .parallel || plan.method == .parallelR2 || plan.method == .balanced4 || plan.method == .parallelR2Shared {
            inputs.append(contentsOf: [scores, gate])
            return plan.launch(inputs).first
        }
        let down = plan.launch(inputs)
        guard down.count == 2 else { return nil }
        return Qwen4ExpMoEDecodeFolds.combine(
            routed: down[1], scores: scores, sharedGate: gate, shared: down[0],
            outputShape: [rows, 2048])
    }

    // MARK: - Preparation

    static func prepare(_ layers: [Qwen4ExpDecoderLayer]) {
        typealias Folds = Qwen4ExpMoEDecodeFolds
        lock.withLock { selected.removeAll() }
        guard allowed, layers.count >= 3, Device.defaultDevice().deviceType == .gpu,
            Folds.isEnabled, Folds.frontEnabled, Folds.tailEnabled, Folds.combineEnabled,
            Folds.routerFoldOverride ?? Folds.routerFoldEnabled,
            Folds.routedOverride ?? Folds.routedEnabled, Folds.moeRowsAdjacent(multirow: false),
            Qwen4ExpFusedRouter.isEnabled
        else { return }
        let blocks = [layers[0].mlp, layers[layers.count / 2].mlp, layers[layers.count - 1].mlp]
        for rows in 2 ... 4 {
            let plan = try? withError { _ in try select(blocks, rows: rows) }
            lock.withLock { selected[rows] = plan }
            let name = plan?.method.rawValue ?? "stock"
            let message = "[qwen4-expert-tail] rows=\(rows) selected \(name)\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
    }

    // The MoE normally replays a compiled graph. Time warmed traces on both
    // sides so the cost of constructing the stock launch cannot skew selection.
    private func runner(_ plan: Plan?) -> Run {
        let run: Run = { a in
            let y: MLXArray?
            if let plan {
                y = self.run(plan, a[0], a[1], a[2], a[3], a[4])
            } else {
                y = Qwen4ExpAffineQMV.tryMoETail(
                    sharedX: a[0], shared: shared, routedX: a[1], indices: a[2], routed: routed,
                    scores: a[3], gate: a[4], rows: rows, topK: 8, rowsAdjacent: true)
            }
            guard let y else { return [] }
            return [y]
        }
        return Qwen4ExpCompiledMoE.isEnabled ? compile(inputs: [], outputs: [], run) : run
    }

    private static func select(_ blocks: [Qwen35SparseMoeBlock], rows: Int) throws -> Plan? {
        var problems = [Self]()
        var best = [Run]()
        var probes = [(bank: Int, args: [MLXArray], reference: MLXArray)]()
        for (i, block) in blocks.enumerated() {
            let args = inputs(rows: rows, common: [0, 2, 4][i])
            guard
                let shared = Qwen4ExpMoEDecodeFolds.qmvPacking(
                    block.sharedExpert.downProj, rows: rows),
                let banks = block.switchMLP.qwen4DecodeBanks(args[2])
            else { return nil }
            let problem = Self(shared: shared, routed: banks.down, rows: rows)
            guard problem.validBanks else { return nil }
            let run = problem.runner(nil)
            guard let reference = run(args).first else { return nil }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(reference)
            problems.append(problem)
            best.append(run)
            probes.append((i, args, reference))
        }

        // Check full overlap with rotated ranks and isolate each projection.
        // A rounding error on a lightly weighted slot can disappear in a mix.
        let overlap = inputs(rows: rows, common: 8)
        for k in -1 ... 8 {
            var args = overlap
            if k >= 0 {
                var weights = [Float](repeating: 0, count: rows * 8)
                if k < 8 {
                    for t in 0 ..< rows { weights[t * 8 + k] = 1 }
                    args[0] = MLXArray.zeros([1, rows, 512], dtype: .bfloat16)
                } else {
                    args[4] = MLXArray([Float](repeating: 32, count: rows))
                        .reshaped(1, rows, 1).asType(.bfloat16)
                }
                args[3] = MLXArray(weights).reshaped(rows, 8).asType(.bfloat16)
            }
            guard let reference = best[0](args).first else { return nil }
            try checkedEval(reference)
            probes.append((0, args, reference))
        }

        let forced = pick(rows: rows)
        var candidates: [Method] = forced.map { [$0] } ?? [.parallel, .split, .parallelR2, .balanced4]
        if forced == nil && Self.sharedRowsEnabled {
            candidates.append(.parallelR2Shared)
        }
        var winner: Plan?
        for method in candidates {
            let trial = try? withError { error -> (Plan, [Run])? in
                let plan = makePlan(method, rows: rows)
                try error.check()
                let runs = problems.map { $0.runner(plan) }
                for p in probes {
                    guard let result = runs[p.bank](p.args).first else { return nil }
                    try error.check()
                    try checkedEval(result)
                    guard Qwen4ExpPrefillMoE.sameBits(result, p.reference) else { return nil }
                }
                try error.check()
                let name = winner?.method.rawValue ?? "stock"
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "expert tail \(method.rawValue) vs \(name) rows=\(rows)", outputs: 1
                ) { useCandidate, i in
                    (useCandidate ? runs[i] : best[i])(probes[i].args)
                }
                try error.check()
                return faster || forced != nil ? (plan, runs) : nil
            }
            if let trial { (winner, best) = trial }
        }
        return winner
    }

    // Synthetic rows, real banks. Cover disjoint and overlapping expert sets
    // at varying ranks, including the first and last expert. No router work.
    private static func inputs(rows: Int, common: Int) -> [MLXArray] {
        let seed = UInt64(0x5441_494C + 64 * rows + common)
        var ids = [UInt32]()
        var scores = [Float]()
        for t in 0 ..< rows {
            for k in 0 ..< 8 {
                let rank = (k + t * 3) % 8
                let expert = rank < common ? 255 - rank : ((t * 8 + rank) * 37) % 241
                ids.append(UInt32(expert))
                scores.append(Float(k + 1) / 36)
            }
        }
        return [
            MLXRandom.normal([1, rows, 512], key: MLXRandom.key(seed)).asType(.bfloat16),
            MLXRandom.normal([rows * 8, 512], key: MLXRandom.key(seed + 1)).asType(.bfloat16),
            MLXArray(ids).reshaped(rows, 8), MLXArray(scores).reshaped(rows, 8).asType(.bfloat16),
            MLXRandom.normal([1, rows, 1], key: MLXRandom.key(seed + 2)).asType(.bfloat16),
        ]
    }

    // MARK: - Kernels

    private static let names = ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r"]
    private static let dedupNames = [
        "xs", "w_s", "s_s", "b_s", "xr", "u_expert", "u_slot_mask", "u_count",
        "w_r", "s_r", "b_r",
    ]
    private static let balanced: MLXFast.MLXFastKernel = {
        let laneSum = Qwen4ExpLaneSums.on("tail")
        if laneSum { Qwen4ExpLaneSums.report("qwen4_tail_balanced_packed_parallel", applied: true) }
        return MLXFast.metalKernel(
            name: "qwen4_tail_balanced_packed_parallel", inputNames: names + ["scores", "gate"],
            outputNames: ["y"],
            source: laneSum ? balancedLaneSource : balancedSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader
                + (laneSum ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader),
            ensureRowContiguous: true)
    }()
    private static let parallel: MLXFast.MLXFastKernel = {
        let laneSum = Qwen4ExpLaneSums.on("tail")
        if laneSum { Qwen4ExpLaneSums.report("qwen4_tail_packed_parallel", applied: true) }
        return MLXFast.metalKernel(
            name: "qwen4_tail_packed_parallel", inputNames: names + ["scores", "gate"],
            outputNames: ["y"],
            source: laneSum ? parallelLaneSource : parallelSource,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader
                + (laneSum ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader),
            ensureRowContiguous: true)
    }()
    private static let split = MLXFast.metalKernel(
        name: "qwen4_tail_packed_split", inputNames: names,
        outputNames: ["ys", "yr"], source: splitSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)
    private static let compactKernel = MLXFast.metalKernel(
        name: "qwen4_moe_tail_compact", inputNames: ["idx"],
        outputNames: ["u_expert", "u_slot_mask", "u_count"], source: compactSource,
        header: "using namespace metal;\n", ensureRowContiguous: true)
    private static let dedupKernel = MLXFast.metalKernel(
        name: "qwen4_moe_tail_dedup", inputNames: dedupNames,
        outputNames: ["ys", "yr"], source: dedupSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)

    private static let parallelShared = MLXFast.metalKernel(
        name: "qwen4_tail_packed_parallel_shared", inputNames: names + ["scores", "gate"],
        outputNames: ["y"], source: parallelSharedSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)

    /// `.parallelR2`, `.balanced4`, or `.parallelR2Shared` over the eight rows of two windows, one output a window.
    static func pairedWindowsLaunch() -> MLXFast.MLXFastKernel.Launch? {
        let laneSum = Qwen4ExpLaneSums.on("tail")
        let hdr = Qwen4ExpMoEFrontDedup.frontDedupHeader
            + (laneSum ? "\n" + Qwen4ExpLaneSums.header + "\n" + downLaneHeader : "\n" + downHeader)
        guard allowed, let method4 = lock.withLock({ selected[4]?.method }),
            method4 == .parallelR2 || method4 == .parallelR2Shared || method4 == .balanced4
        else { return nil }
        if method4 == .balanced4 {
            let store = "y[t * N + n + channel] = "
            let src = laneSum ? balancedLaneSource : balancedSource
            guard src.components(separatedBy: store).count == 2 else { return nil }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_tail_paired_balanced4", inputNames: names + ["scores", "gate"],
                outputNames: ["y", "y2"],
                source: src.replacingOccurrences(
                    of: store, with: "(t < 4u ? y : y2)[(t % 4u) * N + n + channel] = "),
                header: hdr, ensureRowContiguous: true)
            return kernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4)],
                grid: (32, 10 * 8, 512), threadGroup: (32, 10, 1),
                outputShapes: [[1, 4, 2048], [1, 4, 2048]], outputDTypes: [.bfloat16, .bfloat16])
        }
        let store = "y[t * N + n + lane] = "
        let src = laneSum ? parallelLaneSource : parallelSource
        guard src.components(separatedBy: store).count == 2 else { return nil }
        let kernel = MLXFast.metalKernel(
            name: "qwen4_tail_paired_windows", inputNames: names + ["scores", "gate"],
            outputNames: ["y", "y2"],
            source: src.replacingOccurrences(
                of: store, with: "(t < 4u ? y : y2)[(t % 4u) * N + n + lane] = "),
            header: hdr, ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("N", 2048), ("R", 2)],
            grid: (32, 9 * 8, 1024), threadGroup: (32, 9, 1),
            outputShapes: [[1, 4, 2048], [1, 4, 2048]], outputDTypes: [.bfloat16, .bfloat16])
    }

    /// 2-tokens-per-TG `.parallelR2` over the eight rows of two windows (4x `w_s` reads, 4,096 TGs).
    static func pairedWindows2RowLaunch() -> Launch? {
        let store = "y[(baseT + dt) * N + n + lane] = "
        guard allowed, parallelSharedSource.components(separatedBy: store).count == 2 else { return nil }
        let kernel = MLXFast.metalKernel(
            name: "qwen4_tail_paired_2row", inputNames: names + ["scores", "gate"],
            outputNames: ["y", "y2"],
            source: parallelSharedSource.replacingOccurrences(
                of: store, with: "((baseT + dt) < 4u ? y : y2)[((baseT + dt) % 4u) * N + n + lane] = "),
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
            ensureRowContiguous: true)
        return kernel.prepare(
            template: [("T", DType.bfloat16), ("N", 2048), ("R", 2), ("G", 2)],
            grid: (32, 4, 1024), threadGroup: (32, 17, 1),
            outputShapes: [[1, 4, 2048], [1, 4, 2048]], outputDTypes: [.bfloat16, .bfloat16])
    }

    /// 8-row deduplicated tail (`compact8` + `dedup8` + `combine8`) for two windows.
    static func pairedWindowsDedupLaunches(r: Int = 2) -> (compact: Launch, dedup: Launch, combine: Launch)? {
        guard allowed, r == 2 || r == 4 else { return nil }
        let compactK = MLXFast.metalKernel(
            name: "qwen4_moe_tail_compact8", inputNames: ["idx"],
            outputNames: ["u_expert", "u_mask_lo", "u_mask_hi", "u_count"],
            source: compact8Source, header: "using namespace metal;\n", ensureRowContiguous: true)
        let dedupK = MLXFast.metalKernel(
            name: "qwen4_moe_tail_dedup8",
            inputNames: [
                "xs", "w_s", "s_s", "b_s", "xr", "u_expert", "u_mask_lo", "u_mask_hi", "u_count",
                "w_r", "s_r", "b_r",
            ],
            outputNames: ["ys", "yr"], source: dedup8Source,
            header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
            ensureRowContiguous: true)
        let combineK = MLXFast.metalKernel(
            name: "qwen4_moe_tail_combine8",
            inputNames: ["ys", "yr", "scores", "gate"], outputNames: ["y", "y2"],
            source: combine8Source, header: Qwen4ExpMoEFrontDedup.frontDedupHeader,
            ensureRowContiguous: true)
        let compact = compactK.prepare(
            grid: (64, 1, 1), threadGroup: (64, 1, 1),
            outputShapes: [[64], [64], [64], [1]],
            outputDTypes: [.uint32, .uint32, .uint32, .uint32])
        let dedup = dedupK.prepare(
            template: [("T", DType.bfloat16), ("N", 2048), ("W", 8), ("R", r)],
            grid: (32, 2 * (1 + 64), 2048 / (2 * r)), threadGroup: (32, 2, 1),
            outputShapes: [[8, 2048], [64, 2048]], outputDTypes: [.bfloat16, .bfloat16])
        let combine = combineK.prepare(
            template: [("T", DType.bfloat16), ("N", 2048)],
            grid: (32, 8, 64), threadGroup: (32, 1, 1),
            outputShapes: [[1, 4, 2048], [1, 4, 2048]], outputDTypes: [.bfloat16, .bfloat16])
        return (compact, dedup, combine)
    }

    private static func makePlan(_ method: Method, rows: Int) -> Plan {
        var compact: Launch?
        let launch: Launch
        switch method {
        case .balanced4:
            launch = balanced.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 4)],
                grid: (32, 10 * rows, 512), threadGroup: (32, 10, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .parallel, .parallelR2:
            let r = method == .parallelR2 ? 2 : 4
            launch = parallel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", r)],
                grid: (32, 9 * rows, 2048 / r), threadGroup: (32, 9, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .parallelR2Shared:
            let g = rows == 3 ? 3 : 2
            launch = parallelShared.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", 2), ("G", g)],
                grid: (32, rows / g, 1024), threadGroup: (32, g * 8 + 1, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .split, .splitR2:
            let r = method == .splitR2 ? 2 : 4
            launch = split.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("W", rows), ("R", r)],
                grid: (32, 2 * (1 + 8 * rows), 2048 / (2 * r)), threadGroup: (32, 2, 1),
                outputShapes: [[rows, 2048], [rows, 8, 2048]],
                outputDTypes: [.bfloat16, .bfloat16])
        case .dedup4, .dedup2:
            let r = method == .dedup2 ? 2 : 4
            compact = compactKernel.prepare(
                template: [("W", rows)],
                grid: (32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows * 8], [rows * 8], [1]],
                outputDTypes: [.uint32, .uint32, .uint32])
            launch = dedupKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("W", rows), ("R", r)],
                grid: (32, 2 * (1 + 8 * rows), 2048 / (2 * r)), threadGroup: (32, 2, 1),
                outputShapes: [[rows, 2048], [rows, 8, 2048]],
                outputDTypes: [.bfloat16, .bfloat16])
        }
        return Plan(method: method, compact: compact, launch: launch, stream: .default)
    }

    // Two packed words per lane. Reuse dec6306d's exact QMV helpers for both
    // projections. In particular the 4-bit down path keeps four-term BF16
    // sums before widening, unlike the routed gate/up projection.
    private static let downHeader = """
        static_assert(alignof(packed_uint2) == 4, "packed weights need scalar alignment");

        template <typename T, int BITS, int ROWS, int R>
        inline void tail_down(
            const device T* x, const device uint* w, const device T* scales,
            const device T* biases, uint first, uint lane, thread vec<T, R>* out) {
          constexpr int VPT = 64 / BITS;
          constexpr int GS = BITS == 4 ? 64 : 128;
          float acc[ROWS][R] = {};
          #pragma unroll
          for (uint col = 0; col < 512; col += 32 * VPT) {
            uint2 words[R];
            float s[R], b[R];
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
              const uint p = (first + r) * (512 * BITS / 32) + col * BITS / 32 + lane * 2;
              const uint g = (first + r) * (512 / GS) + (col + lane * VPT) / GS;
              words[r] = uint2(*(const device packed_uint2*)(w + p));
              s[r] = float(scales[g]);
              b[r] = float(biases[g]);
            }
            #pragma unroll
            for (uint t = 0; t < ROWS; ++t) {
              float xv[VPT];
              const float sum = dedup_qmv_load_vector<T, VPT, BITS>(
                  x + t * 512 + col + lane * VPT, xv);
              #pragma unroll
              for (uint r = 0; r < R; ++r) {
                acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                    (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
              }
            }
          }
          #pragma unroll
          for (uint t = 0; t < ROWS; ++t) {
            #pragma unroll
            for (uint r = 0; r < R; ++r) out[t][r] = T(simd_sum(acc[t][r]));
          }
        }
        """

    private static let downLaneHeader = """
        static_assert(alignof(packed_uint2) == 4, "packed weights need scalar alignment");

        template <typename T, int BITS, int R>
        inline T tail_down_lane(
            const device T* x, const device uint* w, const device T* scales,
            const device T* biases, uint first, uint lane) {
          constexpr int VPT = 64 / BITS;
          constexpr int GS = BITS == 4 ? 64 : 128;
          float acc[R] = {};
          #pragma unroll
          for (uint col = 0; col < 512; col += 32 * VPT) {
            uint2 words[R];
            float s[R], b[R];
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
              const uint p = (first + r) * (512 * BITS / 32) + col * BITS / 32 + lane * 2;
              const uint g = (first + r) * (512 / GS) + (col + lane * VPT) / GS;
              words[r] = uint2(*(const device packed_uint2*)(w + p));
              s[r] = float(scales[g]);
              b[r] = float(biases[g]);
            }
            float xv[VPT];
            const float sum = dedup_qmv_load_vector<T, VPT, BITS>(
                x + col + lane * VPT, xv);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
              acc[r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                  (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
            }
          }
          return T(qwen4_lane_sum<R>(acc, lane));
        }
        """

    private static let parallelLaneSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[8 * R];
        T value;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          value = tail_down_lane<T, 4, R>(xr + slot * 512, w_r, s_r, b_r, first, lane);
          if (lane < R) products[sg * R + lane] = T(float(value) * float(scores[slot]));
        } else {
          value = tail_down_lane<T, 8, R>(xs + t * 512, w_s, s_s, b_s, n, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 8 && lane < R) {
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + lane]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * value;
          y[t * N + n + lane] = acc + weighted;
        }
        """

    private static let balancedLaneSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[8 * R];
        T value;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          value = tail_down_lane<T, 4, R>(xr + slot * 512, w_r, s_r, b_r, first, lane);
          if (lane < R) products[sg * R + lane] = T(float(value) * float(scores[slot]));
        } else {
          value = tail_down_lane<T, 8, 2>(xs + t * 512, w_s, s_s, b_s, n + 2 * (sg - 8), lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 8 && lane < 2) {
          const uint channel = 2 * (sg - 8) + lane;
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + channel]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * value;
          y[t * N + n + channel] = acc + weighted;
        }
        """

    private static let balancedSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[8 * R];
        vec<T, R> quad;
        vec<T, 2> sharedPair;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane < R) products[sg * R + lane] = T(float(quad[lane]) * float(scores[slot]));
        } else {
          tail_down<T, 8, 1, 2>(xs + t * 512, w_s, s_s, b_s, n + 2 * (sg - 8), lane, &sharedPair);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 8 && lane < 2) {
          const uint channel = 2 * (sg - 8) + lane;
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + channel]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * sharedPair[lane];
          y[t * N + n + channel] = acc + weighted;
        }
        """

    // Round and weight each routed result in its producing SIMD group. Only
    // those products cross the barrier. The shared group keeps its projection
    // in registers and performs the eight sequential BF16 additions.
    private static let parallelSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[8 * R];
        vec<T, R> quad;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane < R) products[sg * R + lane] = T(float(quad[lane]) * float(scores[slot]));
        } else {
          tail_down<T, 8, 1, R>(xs + t * 512, w_s, s_s, b_s, n, lane, &quad);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 8 && lane < R) {
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * R + lane]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * quad[lane];
          y[t * N + n + lane] = acc + weighted;
        }
        """

    // One shared task for all rows, then one independent task per routed
    // slot. Adjacent groups visit the same channel tile across the window.
    private static let splitSource = """
        const uint job = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * (2 * R)
            + simdgroup_index_in_threadgroup * R;
        const uint lane = thread_index_in_simdgroup;
        if (job == 0) {
          vec<T, R> shared[W];
          tail_down<T, 8, W, R>(xs, w_s, s_s, b_s, n, lane, shared);
          if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < W; ++t) *(device vec<T, R>*)(ys + t * N + n) = shared[t];
          }
        } else {
          const uint slot = job - 1;
          const uint first = idx[slot] * N + n;
          vec<T, R> quad;
          tail_down<T, 4, 1, R>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane == 0) *(device vec<T, R>*)(yr + slot * N + n) = quad;
        }
        """

    // Single-SIMD-group compaction of `idx [W, 8]` into unique experts + slot bitmasks.
    private static let compactSource = """
        constexpr uint total = W * 8;
        static_assert(total <= 32, "one lane per slot");
        const uint lane = thread_index_in_simdgroup;
        const uint e = lane < total ? idx[lane] : 0xFFFFFFFFu;
        uint mask = 0u;
        bool first = lane < total;
        _Pragma("clang loop unroll(full)")
        for (ushort j = 0; j < total; ++j) {
          const bool match = simd_shuffle(e, j) == e;
          first = first && !(match && uint(j) < lane);
          mask |= match ? (1u << uint(j)) : 0u;
        }
        const uint index = simd_prefix_exclusive_sum(uint(first));
        if (first) {
          u_expert[index] = e;
          u_slot_mask[index] = mask;
        }
        if (lane == 31u) {
          u_count[0] = index + uint(first);
        }
        """

    // Stream each unique routed expert's 4-bit w2 weights ONCE across all slots
    // in `u_slot_mask[u]` (K=512 fits in a single 32*16 lane tile).
    private static let dedupSource = """
        const uint job = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * (2 * R)
            + simdgroup_index_in_threadgroup * R;
        const uint lane = thread_index_in_simdgroup;
        if (job == 0) {
          vec<T, R> shared[W];
          tail_down<T, 8, W, R>(xs, w_s, s_s, b_s, n, lane, shared);
          if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < W; ++t) *(device vec<T, R>*)(ys + t * N + n) = shared[t];
          }
          return;
        }
        const uint u = job - 1;
        if (u >= u_count[0]) return;
        const uint first = u_expert[u] * N + n;
        uint2 words[R];
        float s[R], b[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          const uint p = (first + r) * 64 + lane * 2;
          const uint g = (first + r) * 8 + lane / 4;
          words[r] = uint2(*(const device packed_uint2*)(w_r + p));
          s[r] = float(s_r[g]);
          b[r] = float(b_r[g]);
        }
        uint mask = u_slot_mask[u];
        while (mask != 0u) {
          const uint slot = ctz(mask);
          mask &= mask - 1u;
          float xv[16];
          const float sum = dedup_qmv_load_vector<T, 16, 4>(
              xr + slot * 512 + lane * 16, xv);
          vec<T, R> out;
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            float acc = 0.0f;
            acc += dedup_qmv_qdot_bytes<16, 4>(
                (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
            out[r] = T(simd_sum(acc));
          }
          if (lane == 0) *(device vec<T, R>*)(yr + slot * N + n) = out;
        }
        """

    private static let parallelSharedSource = """
        const uint baseT = threadgroup_position_in_grid.y * uint(G);
        const uint n = threadgroup_position_in_grid.z * R;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[G * 8 * R];
        vec<T, R> shared[G];
        if (sg < uint(G * 8)) {
          const uint dt = sg / 8u;
          const uint k = sg % 8u;
          const uint slot = (baseT + dt) * 8u + k;
          const uint first = idx[slot] * N + n;
          vec<T, R> quad;
          tail_down<T, 4, 1, R>(xr + slot * 512u, w_r, s_r, b_r, first, lane, &quad);
          if (lane < R) products[(dt * 8u + k) * R + lane] = T(float(quad[lane]) * float(scores[slot]));
        } else {
          tail_down<T, 8, G, R>(xs + baseT * 512u, w_s, s_s, b_s, n, lane, shared);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= uint(G * 8) && lane < R) {
          #pragma unroll
          for (uint dt = 0; dt < uint(G); ++dt) {
            T acc = T(0.0f);
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) acc = T(float(acc) + float(products[(dt * 8u + k) * R + lane]));
            const T s = DedupSharedSigmoid()(gate[baseT + dt]);
            const T weighted = s * shared[dt][lane];
            y[(baseT + dt) * N + n + lane] = acc + weighted;
          }
        }
        """

    private static let compact8Source = """
        const uint lane = thread_position_in_threadgroup.x;
        const uint e = idx[lane];
        threadgroup uint shared_e[64];
        threadgroup uint shared_first[64];
        shared_e[lane] = e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mask_lo = 0u, mask_hi = 0u;
        bool is_first = true;
        #pragma unroll
        for (uint j = 0u; j < 32u; ++j) {
          if (shared_e[j] == e) {
            mask_lo |= 1u << j;
            if (j < lane) is_first = false;
          }
        }
        #pragma unroll
        for (uint j = 32u; j < 64u; ++j) {
          if (shared_e[j] == e) {
            mask_hi |= 1u << (j - 32u);
            if (j < lane) is_first = false;
          }
        }
        shared_first[lane] = is_first ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_first) {
          uint index = 0u;
          for (uint j = 0u; j < lane; ++j) index += shared_first[j];
          u_expert[index] = e;
          u_mask_lo[index] = mask_lo;
          u_mask_hi[index] = mask_hi;
        }
        if (lane == 63u) {
          uint total_u = 0u;
          for (uint j = 0u; j < 64u; ++j) total_u += shared_first[j];
          u_count[0] = total_u;
        }
        """

    private static let dedup8Source = """
        const uint job = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * (2 * R)
            + simdgroup_index_in_threadgroup * R;
        const uint lane = thread_index_in_simdgroup;
        if (job == 0) {
          vec<T, R> shared[W];
          tail_down<T, 8, W, R>(xs, w_s, s_s, b_s, n, lane, shared);
          if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < W; ++t) *(device vec<T, R>*)(ys + t * N + n) = shared[t];
          }
          return;
        }
        const uint u = job - 1;
        if (u >= u_count[0]) return;
        const uint first = u_expert[u] * N + n;
        uint2 words[R];
        float s[R], b[R];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
          const uint p = (first + r) * 64 + lane * 2;
          const uint g = (first + r) * 8 + lane / 4;
          words[r] = uint2(*(const device packed_uint2*)(w_r + p));
          s[r] = float(s_r[g]);
          b[r] = float(b_r[g]);
        }
        uint mask_lo = u_mask_lo[u];
        while (mask_lo != 0u) {
          const uint slot = ctz(mask_lo);
          mask_lo &= mask_lo - 1u;
          float xv[16];
          const float sum = dedup_qmv_load_vector<T, 16, 4>(
              xr + slot * 512 + lane * 16, xv);
          vec<T, R> out;
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            float acc = 0.0f;
            acc += dedup_qmv_qdot_bytes<16, 4>(
                (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
            out[r] = T(simd_sum(acc));
          }
          if (lane == 0) *(device vec<T, R>*)(yr + slot * N + n) = out;
        }
        uint mask_hi = u_mask_hi[u];
        while (mask_hi != 0u) {
          const uint slot = 32u + ctz(mask_hi);
          mask_hi &= mask_hi - 1u;
          float xv[16];
          const float sum = dedup_qmv_load_vector<T, 16, 4>(
              xr + slot * 512 + lane * 16, xv);
          vec<T, R> out;
          #pragma unroll
          for (uint r = 0; r < R; ++r) {
            float acc = 0.0f;
            acc += dedup_qmv_qdot_bytes<16, 4>(
                (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
            out[r] = T(simd_sum(acc));
          }
          if (lane == 0) *(device vec<T, R>*)(yr + slot * N + n) = out;
        }
        """

    private static let combine8Source = """
        const uint t = threadgroup_position_in_grid.y;
        const uint c = threadgroup_position_in_grid.z * 32u + thread_index_in_simdgroup;
        T acc = T(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
          const uint slot = t * 8u + k;
          const T prod = T(float(yr[slot * uint(N) + c]) * float(scores[slot]));
          acc = T(float(acc) + float(prod));
        }
        const T s = DedupSharedSigmoid()(gate[t]);
        const T weighted = s * ys[t * uint(N) + c];
        (t < 4u ? y : y2)[(t % 4u) * uint(N) + c] = acc + weighted;
        """
}
