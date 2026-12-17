// Copyright © 2026 Eigen Labs / Darkbloom.
//
// A3B short windows. Both schedules use the original slots from any front.
// DARKBLOOM_QWEN4_MOE_PACKED_TAIL=0 keeps tryMoETail at every width.

import Foundation
import MLX
import MLXLMCommon

struct Qwen4ExpExpertTail {
    typealias Packed = Qwen4ExpMoEDecodeFolds.Packed
    private typealias Launch = MLXFast.MLXFastKernel.Launch
    private typealias Run = ([MLXArray]) -> [MLXArray]

    let shared: Packed
    let routed: Packed
    let rows: Int

    private enum Method: String {
        case parallel, split, parallelR2, parallelR2Packed, splitR2, dedup4, dedup2
    }

    private struct Plan {
        let method: Method
        let compact: Launch?
        let launch: Launch
        let stream: StreamOrDevice
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Plan]()
    nonisolated(unsafe) private static var packedFactors = [ObjectIdentifier: MLXArray]()
    private static let enabled =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_PACKED_TAIL")
        && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_TAIL_LANE_COMBINE")
        && Qwen4ExpAffineQMV.tailParallelEnabled

    /// Kill switch for Cannon #4: packed uint32 (scale, bias) pairs in
    /// `parallelR2` (`DARKBLOOM_QWEN4_MOE_R2_PACKED_FACTORS=0`).
    static let r2PackedFactorsEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_R2_PACKED_FACTORS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    static func packSharedFactors(_ shared: Packed) -> MLXArray? {
        guard shared.scales.dtype == .bfloat16, shared.biases.dtype == .bfloat16,
            shared.scales.shape == [2048, 4], shared.biases.shape == [2048, 4]
        else { return nil }
        return stacked([shared.scales, shared.biases], axis: -1)
            .view(dtype: .uint32)
            .reshaped(1024, 2, 4)
            .transposed(0, 2, 1)
            .contiguous()
    }

    static func packRoutedFactors(_ routed: Packed) -> MLXArray? {
        guard routed.scales.dtype == .bfloat16, routed.biases.dtype == .bfloat16,
            routed.scales.shape == [256, 2048, 8], routed.biases.shape == [256, 2048, 8]
        else { return nil }
        return stacked([routed.scales, routed.biases], axis: -1)
            .view(dtype: .uint32)
            .reshaped(256, 1024, 2, 8)
            .transposed(0, 1, 3, 2)
            .contiguous()
    }

    static func forceR2PackedForTesting(_ layers: [Qwen4ExpDecoderLayer], rows: Int) {
        let plan = makePlan(.parallelR2Packed, rows: rows)
        var map = [ObjectIdentifier: MLXArray]()
        for layer in layers {
            if let sh = Qwen4ExpMoEDecodeFolds.qmvPacking(layer.mlp.sharedExpert.downProj, rows: rows),
                let s = packSharedFactors(sh)
            {
                eval(s)
                map[ObjectIdentifier(sh.weight)] = s
            }
            if let banks = layer.mlp.switchMLP.qwen4DecodeBanks(MLXArray.zeros([rows, 8], dtype: .uint32)),
                let r = packRoutedFactors(banks.down)
            {
                eval(r)
                map[ObjectIdentifier(banks.down.weight)] = r
            }
        }
        lock.withLock {
            for (k, v) in map { packedFactors[k] = v }
            selected[rows] = plan
        }
    }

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
        if plan.method == .parallelR2Packed {
            let (sbS, sbR) = Self.lock.withLock {
                (
                    Self.packedFactors[ObjectIdentifier(shared.weight)],
                    Self.packedFactors[ObjectIdentifier(routed.weight)]
                )
            }
            guard let sbS, let sbR else {
                // Fallback to unpacked parallelR2 if this bank wasn't packed.
                let fallback = Self.makePlan(.parallelR2, rows: rows)
                return run(fallback, xs, xr, ids, scores, gate)
            }
            return plan.launch([
                xs, shared.weight, sbS, xr, ids, routed.weight, sbR, scores, gate,
            ]).first
        }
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
        if plan.method == .parallel || plan.method == .parallelR2 {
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
        lock.withLock {
            selected.removeAll()
            packedFactors.removeAll()
        }
        guard allowed, layers.count >= 3, Device.defaultDevice().deviceType == .gpu,
            Folds.isEnabled, Folds.frontEnabled, Folds.tailEnabled, Folds.combineEnabled,
            Folds.routerFoldOverride ?? Folds.routerFoldEnabled,
            Folds.routedOverride ?? Folds.routedEnabled, Folds.moeRowsAdjacent(multirow: false),
            Qwen4ExpFusedRouter.isEnabled
        else { return }
        let blocks = [layers[0].mlp, layers[layers.count / 2].mlp, layers[layers.count - 1].mlp]
        var pilotPacked = [ObjectIdentifier: MLXArray]()
        if r2PackedFactorsEnabled {
            let dummy = MLXArray.zeros([2, 8], dtype: .uint32)
            for block in blocks {
                if let sh = Folds.qmvPacking(block.sharedExpert.downProj, rows: 2),
                    let banks = block.switchMLP.qwen4DecodeBanks(dummy),
                    let ps = packSharedFactors(sh),
                    let pr = packRoutedFactors(banks.down)
                {
                    eval(ps, pr)
                    pilotPacked[ObjectIdentifier(sh.weight)] = ps
                    pilotPacked[ObjectIdentifier(banks.down.weight)] = pr
                }
            }
            lock.withLock { packedFactors = pilotPacked }
        }
        var anyPackedWon = false
        for rows in 2 ... 4 {
            let plan = try? withError { _ in try select(blocks, rows: rows) }
            if plan?.method == .parallelR2Packed { anyPackedWon = true }
            lock.withLock { selected[rows] = plan }
            let name = plan?.method.rawValue ?? "stock"
            let message = "[qwen4-expert-tail] rows=\(rows) selected \(name)\n"
            FileHandle.standardError.write(Data(message.utf8))
        }
        if anyPackedWon {
            // Materialize packed factor pairs for all remaining layers up front
            // (zero lazy packing during serving).
            let dummy = MLXArray.zeros([2, 8], dtype: .uint32)
            var allPacked = pilotPacked
            for layer in layers {
                if let sh = Folds.qmvPacking(layer.mlp.sharedExpert.downProj, rows: 2) {
                    let key = ObjectIdentifier(sh.weight)
                    if allPacked[key] == nil, let ps = packSharedFactors(sh) {
                        eval(ps)
                        allPacked[key] = ps
                    }
                }
                if let banks = layer.mlp.switchMLP.qwen4DecodeBanks(dummy) {
                    let key = ObjectIdentifier(banks.down.weight)
                    if allPacked[key] == nil, let pr = packRoutedFactors(banks.down) {
                        eval(pr)
                        allPacked[key] = pr
                    }
                }
            }
            lock.withLock { packedFactors = allPacked }
        } else {
            lock.withLock { packedFactors.removeAll() }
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
        var candidates: [Method] = forced.map { [$0] } ?? [.parallel, .split, .parallelR2]
        if forced == nil, r2PackedFactorsEnabled {
            candidates.append(.parallelR2Packed)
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
                let isNew = method == .parallelR2Packed
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "expert tail \(method.rawValue) vs \(name) rows=\(rows)", outputs: 1,
                    trials: isNew ? 24 : nil, cutoff: isNew ? 0.985 : 0.98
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
    private static let parallel = MLXFast.metalKernel(
        name: "qwen4_tail_packed_parallel", inputNames: names + ["scores", "gate"],
        outputNames: ["y"], source: parallelSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)
    private static let parallelR2PackedKernel = MLXFast.metalKernel(
        name: "qwen4_tail_packed_parallel_r2_pf",
        inputNames: ["xs", "w_s", "sb_s", "xr", "idx", "w_r", "sb_r", "scores", "gate"],
        outputNames: ["y"], source: parallelR2PackedSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)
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

    private static func makePlan(_ method: Method, rows: Int) -> Plan {
        var compact: Launch?
        let launch: Launch
        switch method {
        case .parallel, .parallelR2:
            let r = method == .parallelR2 ? 2 : 4
            launch = parallel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("R", r)],
                grid: (32, 9 * rows, 2048 / r), threadGroup: (32, 9, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .parallelR2Packed:
            launch = parallelR2PackedKernel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048)],
                grid: (32, 9 * rows, 2048 / 2), threadGroup: (32, 9, 1),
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

        // Packed uint2 (scale, bias) pair reader for R=2 tiles. Preserves exact
        // `dedup_qmv_load_vector` 4-term BF16 sums and `dedup_qmv_qdot_bytes`.
        template <typename T, int BITS>
        inline void tail_down_r2_packed(
            const device T* x, const device uint* w, const device uint2* sb_packed,
            uint first, uint lane, thread vec<T, 2>* out) {
          constexpr int VPT = 64 / BITS;
          constexpr int GS = BITS == 4 ? 64 : 128;
          constexpr uint G_STRIDE = 512 / GS;
          const uint pair_base = (first >> 1) * G_STRIDE;
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          #pragma unroll
          for (uint col = 0; col < 512; col += 32 * VPT) {
            const uint g = (col + lane * VPT) / GS;
            const uint2 sb = sb_packed[pair_base + g];
            const ushort2 sb0 = as_type<ushort2>(sb.x);
            const ushort2 sb1 = as_type<ushort2>(sb.y);
            const float s0 = float(as_type<T>(sb0.x));
            const float b0 = float(as_type<T>(sb0.y));
            const float s1 = float(as_type<T>(sb1.x));
            const float b1 = float(as_type<T>(sb1.y));
            const uint p0 = first * (512 * BITS / 32) + col * BITS / 32 + lane * 2;
            const uint p1 = (first + 1) * (512 * BITS / 32) + col * BITS / 32 + lane * 2;
            const uint2 w0 = uint2(*(const device packed_uint2*)(w + p0));
            const uint2 w1 = uint2(*(const device packed_uint2*)(w + p1));
            float xv[VPT];
            const float sum = dedup_qmv_load_vector<T, VPT, BITS>(x + col + lane * VPT, xv);
            acc0 += dedup_qmv_qdot_bytes<VPT, BITS>((const thread uint8_t*)&w0, xv, s0, b0, sum);
            acc1 += dedup_qmv_qdot_bytes<VPT, BITS>((const thread uint8_t*)&w1, xv, s1, b1, sum);
          }
          (*out)[0] = T(simd_sum(acc0));
          (*out)[1] = T(simd_sum(acc1));
        }
        """

    private static let parallelR2PackedSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * 2;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[16];
        vec<T, 2> quad;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          tail_down_r2_packed<T, 4>(
              xr + slot * 512, w_r, (const device uint2*)sb_r, first, lane, &quad);
          if (lane < 2) products[sg * 2 + lane] = T(float(quad[lane]) * float(scores[slot]));
        } else {
          tail_down_r2_packed<T, 8>(
              xs + t * 512, w_s, (const device uint2*)sb_s, n, lane, &quad);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 8 && lane < 2) {
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * 2 + lane]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * quad[lane];
          y[t * N + n + lane] = acc + weighted;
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
}
