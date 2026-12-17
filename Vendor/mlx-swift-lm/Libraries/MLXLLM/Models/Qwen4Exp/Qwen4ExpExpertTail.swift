// Copyright © 2026 Eigen Labs / Darkbloom.
//
// A3B short windows. All schedules use the original slots from any front.
// DARKBLOOM_QWEN4_MOE_PACKED_TAIL=0 keeps tryMoETail at every width.
// DARKBLOOM_QWEN4_MOE_MATCHED_TAIL=0 excludes only SIMD-local weight reuse.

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
        case parallel, split, matched
    }

    private struct Plan {
        let method: Method
        let launch: Launch
        let stream: StreamOrDevice
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var selected = [Int: Plan]()
    private static let enabled =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_PACKED_TAIL")
        && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_TAIL_LANE_COMBINE")
        && Qwen4ExpAffineQMV.tailParallelEnabled

    private static var allowed: Bool {
        enabled && Qwen4ExpAffineQMV.isEnabled() && Qwen4ExpAffineQMV.tailParallelOverride == nil
            && Qwen4ExpAffineQMV.tailLaneCombineOverride == nil
    }

    var validBanks: Bool {
        shared.bits == 8 && shared.groupSize == 128 && routed.bits == 4 && routed.groupSize == 64
            && shared.weight.dtype == .uint32 && shared.weight.shape == [2048, 128]
            && shared.scales.dtype == .bfloat16 && shared.biases.dtype == .bfloat16
            && shared.scales.shape == [2048, 4] && shared.biases.shape == shared.scales.shape
            && routed.weight.dtype == .uint32 && routed.weight.shape == [256, 2048, 64]
            && routed.scales.dtype == .bfloat16 && routed.biases.dtype == .bfloat16
            && routed.scales.shape == [256, 2048, 8] && routed.biases.shape == routed.scales.shape
    }

    private static func resolved(_ rows: Int) -> Plan? {
        guard (2 ... 4).contains(rows), let plan = lock.withLock({ selected[rows] }),
            allowed, plan.stream == .default
        else { return nil }
        return plan
    }

    // Snapshot the actual checked launch. A failed trial must never time its fallback.
    struct Winner {
        let name: String
        let run: (Qwen4ExpExpertTail, Qwen4ExpExpertFront.Output) -> MLXArray?
    }

    static func winner(_ rows: Int) -> Winner? {
        guard let plan = resolved(rows) else { return nil }
        return Winner(name: plan.method.rawValue) { tail, front in
            guard tail.rows == rows, plan.stream == .default, allowed else { return nil }
            return tail.run(
                plan, front.swiglu, front.routed, front.ids, front.scores, front.gateLogit)
        }
    }

    func apply(_ xs: MLXArray, front: Qwen4ExpExpertFront.Output) -> MLXArray? {
        guard let plan = Self.resolved(rows), accepts(xs, front: front) else { return nil }
        return run(plan, xs, front.routed, front.ids, front.scores, front.gateLogit)
    }

    func accepts(_ xs: MLXArray, front: Qwen4ExpExpertFront.Output) -> Bool {
        guard validBanks, xs.dtype == .bfloat16, xs.shape == [1, rows, 512],
            front.routed.dtype == .bfloat16, front.routed.shape == [rows * 8, 512],
            front.ids.dtype == .uint32, front.ids.shape == [rows, 8],
            front.scores.dtype == .bfloat16, front.scores.shape == [rows, 8],
            front.gateLogit.dtype == .bfloat16, front.gateLogit.shape == [1, rows, 1]
        else { return false }
        return true
    }

    private func run(
        _ plan: Plan, _ xs: MLXArray, _ xr: MLXArray, _ ids: MLXArray,
        _ scores: MLXArray, _ gate: MLXArray
    ) -> MLXArray? {
        var inputs = [
            xs, shared.weight, shared.scales, shared.biases, xr, ids,
            routed.weight, routed.scales, routed.biases,
        ]
        if plan.method == .parallel {
            inputs.append(contentsOf: [scores, gate])
            let output = plan.launch(inputs)
            guard output.count == 1, output[0].shape == [rows, 2048], output[0].dtype == .bfloat16
            else { return nil }
            return output[0]
        }
        let down = plan.launch(inputs)
        guard down.count == 2, down[0].shape == [rows, 2048], down[0].dtype == .bfloat16,
            down[1].shape == [rows, 8, 2048], down[1].dtype == .bfloat16
        else { return nil }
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

        let stock = best[0]
        var winner: Plan?
        for method in [Method.parallel, .split, .matched] {
            if method == .matched && !Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_MOE_MATCHED_TAIL") {
                continue
            }
            let trial = try? withError { error -> (Plan, [Run])? in
                let plan = makePlan(method, rows: rows)
                try error.check()
                let runs = problems.map { $0.runner(plan) }
                var checks = probes
                if method == .matched {
                    // Check each nonempty subset of tokens, including experts
                    // first seen after row zero. Keep it out of the timings.
                    var ids = (0 ..< rows * 8).map { UInt32(224 + $0) }
                    for t in 0 ..< rows {
                        var rank = 3 * t
                        for mask in 1 ..< (1 << rows) where mask & (1 << t) != 0 {
                            ids[t * 8 + rank % 8] = UInt32(mask - 1)
                            rank += 1
                        }
                    }
                    var args = overlap
                    args[2] = MLXArray(ids).reshaped(rows, 8)
                    guard let reference = stock(args).first else { return nil }
                    try error.check()
                    try checkedEval(reference)
                    checks.append((0, args, reference))
                }
                for p in checks {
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
                return faster ? (plan, runs) : nil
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
    private static let parallel = MLXFast.metalKernel(
        name: "qwen4_tail_packed_parallel", inputNames: names + ["scores", "gate"],
        outputNames: ["y"], source: parallelSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)
    private static let split = MLXFast.metalKernel(
        name: "qwen4_tail_packed_split", inputNames: names,
        outputNames: ["ys", "yr"], source: splitSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)

    private static let matched = MLXFast.metalKernel(
        name: "qwen4_tail_matched", inputNames: names,
        outputNames: ["ys", "yr"], source: matchedSource,
        header: Qwen4ExpMoEFrontDedup.frontDedupHeader + "\n" + downHeader,
        ensureRowContiguous: true)

    private static func makePlan(_ method: Method, rows: Int) -> Plan {
        let launch: Launch
        switch method {
        case .parallel:
            launch = parallel.prepare(
                template: [("T", DType.bfloat16), ("N", 2048)],
                grid: (32, 9 * rows, 512), threadGroup: (32, 9, 1),
                outputShapes: [[rows, 2048]], outputDTypes: [.bfloat16])
        case .split, .matched:
            let jobs = method == .matched ? 2 + 8 * rows : 1 + 8 * rows
            launch = (method == .matched ? matched : split).prepare(
                template: [("T", DType.bfloat16), ("N", 2048), ("W", rows)],
                grid: (32, 2 * jobs, method == .matched ? 128 : 256), threadGroup: (32, 2, 1),
                outputShapes: [[rows, 2048], [rows, 8, 2048]],
                outputDTypes: [.bfloat16, .bfloat16])
        }
        return Plan(method: method, launch: launch, stream: .default)
    }

    // Two packed words per lane. Reuse dec6306d's exact QMV helpers for both
    // projections. In particular the 4-bit down path keeps four-term BF16
    // sums before widening, unlike the routed gate/up projection.
    private static let downHeader = """
        static_assert(alignof(packed_uint2) == 4, "packed weights need scalar alignment");

        template <typename T, int BITS, int ROWS>
        inline void tail_down4(
            const device T* x, const device uint* w, const device T* scales,
            const device T* biases, uint first, uint lane, thread vec<T, 4>* out) {
          constexpr int VPT = 64 / BITS;
          constexpr int GS = BITS == 4 ? 64 : 128;
          float acc[ROWS][4] = {};
          #pragma unroll
          for (uint col = 0; col < 512; col += 32 * VPT) {
            uint2 words[4];
            float s[4], b[4];
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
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
              for (uint r = 0; r < 4; ++r) {
                acc[t][r] += dedup_qmv_qdot_bytes<VPT, BITS>(
                    (const thread uint8_t*)&words[r], xv, s[r], b[r], sum);
              }
            }
          }
          #pragma unroll
          for (uint t = 0; t < ROWS; ++t) {
            #pragma unroll
            for (uint r = 0; r < 4; ++r) out[t][r] = T(simd_sum(acc[t][r]));
          }
        }
        """

    // Round and weight each routed result in its producing SIMD group. Only
    // those products cross the barrier. The shared group keeps its projection
    // in registers and performs the eight sequential BF16 additions.
    private static let parallelSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * 4;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup T products[32];
        vec<T, 4> quad;
        if (sg < 8) {
          const uint slot = t * 8 + sg;
          const uint first = idx[slot] * N + n;
          tail_down4<T, 4, 1>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane < 4) products[sg * 4 + lane] = T(float(quad[lane]) * float(scores[slot]));
        } else {
          tail_down4<T, 8, 1>(xs + t * 512, w_s, s_s, b_s, n, lane, &quad);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 8 && lane < 4) {
          T acc = T(0.0f);
          #pragma unroll
          for (uint k = 0; k < 8; ++k) acc = T(float(acc) + float(products[k * 4 + lane]));
          const T s = DedupSharedSigmoid()(gate[t]);
          const T weighted = s * quad[lane];
          y[t * N + n + lane] = acc + weighted;
        }
        """

    // One shared task for all rows, then one independent task per routed
    // slot. Adjacent groups visit the same channel tile across the window.
    private static let splitSource = """
        const uint job = threadgroup_position_in_grid.y;
        const uint n = threadgroup_position_in_grid.z * 8 + simdgroup_index_in_threadgroup * 4;
        const uint lane = thread_index_in_simdgroup;
        if (job == 0) {
          vec<T, 4> shared[W];
          tail_down4<T, 8, W>(xs, w_s, s_s, b_s, n, lane, shared);
          if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < W; ++t) *(device vec<T, 4>*)(ys + t * N + n) = shared[t];
          }
        } else {
          const uint slot = job - 1;
          const uint first = idx[slot] * N + n;
          vec<T, 4> quad;
          tail_down4<T, 4, 1>(xr + slot * 512, w_r, s_r, b_r, first, lane, &quad);
          if (lane == 0) *(device vec<T, 4>*)(yr + slot * N + n) = quad;
        }
        """

    // Two shared jobs cover sixteen channels. Each routed job covers the
    // same channels for one slot and every other slot with its expert ID.
    // Only the first occurrence loads weights. There is no global map.
    private static let matchedSource = """
        static_assert(W >= 2 && W <= 4 && N == 2048, "one lane per assignment");
        const uint job = threadgroup_position_in_grid.y;
        const uint tile = threadgroup_position_in_grid.z * 16;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        if (job < 2) {
          const uint n = tile + job * 8 + sg * 4;
          vec<T, 4> shared[W];
          tail_down4<T, 8, W>(xs, w_s, s_s, b_s, n, lane, shared);
          if (lane == 0) {
            #pragma unroll
            for (uint t = 0; t < W; ++t) *(device vec<T, 4>*)(ys + t * N + n) = shared[t];
          }
          return;
        }

        // All lanes agree on the bit set and owner, including at slot 31.
        const uint slot = job - 2;
        const uint id = lane < W * 8 ? idx[lane] : 256u;
        const uint expert = simd_shuffle(id, ushort(slot));
        uint slots = simd_or(id == expert ? (1u << lane) : 0u);
        if ((slots & ((1u << slot) - 1u)) != 0u) return;

        // K=512 is a single 16-value step. Issue all eight independent
        // weight reads before the first dot. Each lane owns one scale/bias
        // pair per four channels, shared by four neighboring lanes.
        const uint n = tile + sg * 8;
        const uint first = expert * N + n;
        uint2 words[8];
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
          const uint pos = (first + r) * 64 + lane * 2;
          words[r] = uint2(*(const device packed_uint2*)(w_r + pos));
        }
        float scales[8], biases[8];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
          const uint pos = first * 8 + j * 32 + lane;
          const uint pair = as_type<uint>(vec<T, 2>(s_r[pos], b_r[pos]));
          #pragma unroll
          for (uint q = 0; q < 4; ++q) {
            const auto v = as_type<vec<T, 2>>(simd_shuffle(pair, ushort(q * 8 + lane / 4)));
            scales[j * 4 + q] = float(v.x);
            biases[j * 4 + q] = float(v.y);
          }
        }

        // One independent dot per (slot, channel). Scatter each rounded
        // projection to its original rank for the existing ordered combine.
        while (slots != 0u) {
          const uint s = ctz(slots);
          slots &= slots - 1u;
          float xv[16];
          const float sum = dedup_qmv_load_vector<T, 16, 4>(xr + s * 512 + lane * 16, xv);
          #pragma unroll
          for (uint j = 0; j < 2; ++j) {
            vec<T, 4> quad;
            #pragma unroll
            for (uint q = 0; q < 4; ++q) {
              const uint r = j * 4 + q;
              float acc = 0.0f;
              acc += dedup_qmv_qdot_bytes<16, 4>(
                  (const thread uint8_t*)&words[r], xv, scales[r], biases[r], sum);
              quad[q] = T(simd_sum(acc));
            }
            if (lane == 0) *(device vec<T, 4>*)(yr + s * N + n + j * 4) = quad;
          }
        }
        """
}
