// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The routed experts' output step (down projections, weighted sum over the 8
// experts, shared combine) for 1-4 row windows: the stock parallel tail's
// source (`qwen4_moe_tail_parallel`, Qwen4ExpAffineQMV.swift) with the combine
// lanes' scores and gate read at the top of the kernel. In the stock kernel
// they are loaded after the threadgroup barrier, so one global-memory round
// trip sits between the last projection and the store of every threadgroup;
// here it overlaps the projections. Same statements and order, so the same
// bits.
//
// Used only where a load-time check found it bit-equal to the stock tail on
// the first, a middle and the last layer's weights AND at least 2% faster for
// that window width (`Qwen4ExpKernelChoice`). Nothing depends on a prompt,
// token or request. Kill: DARKBLOOM_QWEN4_EXPERT_TAIL=0.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpExpertTail {
    static let enabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_EXPERT_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    typealias Packed = (
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
    )

    private static let kernel: MLXFast.MLXFastKernel? = MLXFast.metalKernel(
        name: "qwen4_expert_tail_prefetch",
        inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate"],
        outputNames: ["y"],
        source: expertTailSource,
        header: expertTailAffineHeader + expertTailSharedHeader,
        ensureRowContiguous: true)

    private static let rowsKernel: MLXFast.MLXFastKernel? = {
        let tileRead = "uint quad = threadgroup_position_in_grid.y;"
        let rowRead = "uint b_idx = threadgroup_position_in_grid.z;"
        guard expertTailSource.components(separatedBy: tileRead).count == 2,
            expertTailSource.components(separatedBy: rowRead).count == 2
        else { return nil }
        let source = expertTailSource
            .replacingOccurrences(of: tileRead, with: "uint quad = threadgroup_position_in_grid.z;")
            .replacingOccurrences(of: rowRead, with: "uint b_idx = threadgroup_position_in_grid.y;")
        return MLXFast.metalKernel(
            name: "qwen4_expert_tail_prefetch_rows",
            inputNames: [
                "xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate",
            ],
            outputNames: ["y"],
            source: source,
            header: expertTailAffineHeader + expertTailSharedHeader,
            ensureRowContiguous: true)
    }()

    private static let lock = NSLock()
    nonisolated(unsafe) private static var chosen: [Int: Bool] = [:]
    nonisolated(unsafe) private static var launches: [String: MLXFast.MLXFastKernel.Launch] = [:]

    /// The prefetch tail's output, or nil (the stock tail runs). `force`: the
    /// load-time check and timing call it before a verdict exists.
    static func tail(
        sharedX: MLXArray, shared: Packed, routedX: MLXArray, indices: MLXArray, routed: Packed,
        scores: MLXArray, gate: MLXArray, rows: Int, topK: Int, rowsAdjacent: Bool,
        force: Bool = false
    ) -> MLXArray? {
        guard enabledInProcess, topK == 8, (1 ... 4).contains(rows),
            force || lock.withLock({ chosen[rows] }) == true,
            sharedX.dtype == .bfloat16, routedX.dtype == .bfloat16, scores.dtype == .bfloat16,
            gate.dtype == .bfloat16, indices.dtype == .uint32,
            shared.scales.dtype == .bfloat16, shared.biases.dtype == .bfloat16,
            routed.scales.dtype == .bfloat16, routed.biases.dtype == .bfloat16,
            shared.weight.dtype == .uint32, routed.weight.dtype == .uint32,
            shared.weight.ndim == 2, routed.weight.ndim == 3
        else { return nil }
        let inputDim = sharedX.dim(-1)
        let outputDim = shared.weight.dim(0)
        let sameShapes =
            sharedX.size == rows * inputDim && routedX.size == rows * topK * inputDim
            && indices.size == rows * topK && scores.size == rows * topK && gate.size == rows
            && routed.weight.dim(1) == outputDim && outputDim % 4 == 0
            && shared.weight.dim(1) == inputDim * shared.bits / 32
            && routed.weight.dim(2) == inputDim * routed.bits / 32
            && shared.scales.shape == [outputDim, inputDim / shared.groupSize]
            && shared.biases.shape == shared.scales.shape
            && routed.scales.shape == [routed.weight.dim(0), outputDim, inputDim / routed.groupSize]
            && routed.biases.shape == routed.scales.shape
        guard sameShapes,
            Qwen4ExpAffineQMV.matchesDecodeGeometry(
                tokens: rows, inputDim: inputDim, outputDim: outputDim, bits: shared.bits,
                groupSize: shared.groupSize),
            Qwen4ExpAffineQMV.matchesDecodeGeometry(
                tokens: 1, inputDim: inputDim, outputDim: outputDim, bits: routed.bits,
                groupSize: routed.groupSize)
        else { return nil }
        let adjacent = rowsAdjacent && rows > 1
        guard let kernel = adjacent ? rowsKernel : kernel else { return nil }
        let key =
            "r\(rows) a\(adjacent) k\(inputDim) n\(outputDim) bs\(shared.bits) g\(shared.groupSize) br\(routed.bits) g\(routed.groupSize)"
        let launch: MLXFast.MLXFastKernel.Launch = lock.withLock {
            if let cached = launches[key] { return cached }
            let pptS = Qwen4ExpAffineQMV.packsPerThread(
                inputDim: inputDim, outputDim: outputDim, bits: shared.bits)
            let pptR = Qwen4ExpAffineQMV.packsPerThread(
                inputDim: inputDim, outputDim: outputDim, bits: routed.bits)
            let built = kernel.prepare(
                template: [
                    ("T", DType.bfloat16), ("K_SIZE", inputDim), ("N_SIZE", outputDim),
                    ("TOPK", topK), ("BITS_S", shared.bits), ("GS_S", shared.groupSize),
                    ("PPT_S", pptS), ("BITS_R", routed.bits), ("GS_R", routed.groupSize),
                    ("PPT_R", pptR),
                ],
                grid: adjacent
                    ? (32, (topK + 1) * rows, outputDim / 4)
                    : (32, (topK + 1) * (outputDim / 4), rows),
                threadGroup: (32, topK + 1, 1),
                outputShapes: [[rows, outputDim]],
                outputDTypes: [DType.bfloat16])
            launches[key] = built
            return built
        }
        return launch([
            sharedX, shared.weight, shared.scales, shared.biases, routedX, indices, routed.weight,
            routed.scales, routed.biases, scores, gate,
        ]).first
    }

    /// Bit check against the stock tail on the first, a middle and the last
    /// layer (both grids, widths 1-4), then timing per width; a width is used
    /// only if every check matched and the kernel was at least 2% faster.
    static func preCheck(_ model: Qwen4ExpTextModelInner) {
        guard enabledInProcess, !model.layers.isEmpty else { return }
        let count = model.layers.count
        let picks = [0, count / 2, count - 1]
        struct Bank {
            let shared: Packed
            let routed: Packed
        }
        var banks: [Bank] = []
        for index in picks {
            let block = model.layers[index].mlp
            guard let shared = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.downProj, rows: 1),
                let decode = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([1, 8], dtype: .uint32))
            else {
                FileHandle.standardError.write(
                    Data("[qwen4-expert-tail] layer \(index) banks unavailable: off\n".utf8))
                return
            }
            banks.append(Bank(shared: shared, routed: decode.down))
        }
        // Reuse evaluated probes so the timed trials measure the projection,
        // without building and executing five synthetic input arrays each time.
        typealias Probe = (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray)
        var probes = [Int: Probe]()
        func inputs(_ rows: Int, _ layer: Int, _ probe: Int) -> (
            MLXArray, MLXArray, MLXArray, MLXArray, MLXArray
        ) {
            let slot = layer * 2 + probe
            if let ready = probes[slot] { return ready }
            let inputDim = banks[layer].shared.weight.dim(1) * 32 / banks[layer].shared.bits
            let experts = banks[layer].routed.weight.dim(0)
            let seed = UInt64(0xE7_0000 + 1000 * rows + 100 * layer + probe)
            let xs = (MLXRandom.normal([rows, inputDim], key: MLXRandom.key(seed)) * 0.7)
                .asType(.bfloat16)
            let xr = (MLXRandom.normal(
                [rows * 8, inputDim], key: MLXRandom.key(seed &+ 7)) * 0.7).asType(.bfloat16)
            let ids = (0 ..< rows * 8).map { UInt32(($0 * 37 + layer * 11 + probe * 5) % experts) }
            let scores = MLXRandom.uniform(
                low: Float(0), high: Float(1), [rows * 8], key: MLXRandom.key(seed &+ 13))
                .asType(.bfloat16)
            let gate = (MLXRandom.normal([rows], key: MLXRandom.key(seed &+ 17)) * 2)
                .asType(.bfloat16)
            let indices = MLXArray(ids)
            eval(xs, xr, indices, scores, gate)
            let ready = (xs, xr, indices, scores, gate)
            probes[slot] = ready
            return ready
        }
        func stock(_ rows: Int, _ layer: Int, _ probe: Int, adjacent: Bool) -> MLXArray? {
            let (xs, xr, ids, scores, gate) = inputs(rows, layer, probe)
            return Qwen4ExpAffineQMV.tryMoETail(
                sharedX: xs, shared: banks[layer].shared, routedX: xr, indices: ids,
                routed: banks[layer].routed, scores: scores, gate: gate, rows: rows, topK: 8,
                maxRows: 7, rowsAdjacent: adjacent)
        }
        func mine(_ rows: Int, _ layer: Int, _ probe: Int, adjacent: Bool) -> MLXArray? {
            let (xs, xr, ids, scores, gate) = inputs(rows, layer, probe)
            return tail(
                sharedX: xs, shared: banks[layer].shared, routedX: xr, indices: ids,
                routed: banks[layer].routed, scores: scores, gate: gate, rows: rows, topK: 8,
                rowsAdjacent: adjacent, force: true)
        }
        for rows in 1 ... 4 {
            probes.removeAll(keepingCapacity: true)
            var exact = true
            for layer in 0 ..< banks.count where exact {
                for adjacent in [false, true] where exact {
                    for probe in 0 ..< 2 where exact {
                        guard let want = stock(rows, layer, probe, adjacent: adjacent),
                            let got = mine(rows, layer, probe, adjacent: adjacent)
                        else {
                            exact = false
                            break
                        }
                        CBv2DeferredHostFill.resolveBeforeEvaluation()
                        eval(want, got)
                        exact =
                            want.shape == got.shape && want.dtype == got.dtype
                            && arrayEqual(want.view(dtype: .uint16), got.view(dtype: .uint16))
                                .item(Bool.self)
                    }
                }
            }
            var faster = false
            if exact {
                do {
                    faster = try Qwen4ExpKernelChoice.preferAlternative(
                        "expert-tail rows\(rows)", outputs: 1
                    ) { alternative, i in
                        let layer = i % banks.count
                        let out =
                            alternative
                            ? mine(rows, layer, 0, adjacent: true) : stock(rows, layer, 0, adjacent: true)
                        return out.map { [$0] } ?? []
                    }
                } catch {
                    faster = false
                }
            }
            lock.withLock { chosen[rows] = exact && faster }
            FileHandle.standardError.write(
                Data(
                    "[qwen4-expert-tail] rows \(rows): \(exact ? "bit-equal" : "MISMATCH") \(exact && faster ? "selected" : "stock tail kept")\n"
                        .utf8))
        }
    }
}
