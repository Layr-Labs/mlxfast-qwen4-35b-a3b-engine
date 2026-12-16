// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Qwen4 MoE decode launches folded with exact arithmetic (B1 decode and
// short verify columns). Each fold reproduces the unfused launches' values:
//
// - shared expert front: gate, up, the compiled SwiGLU and the N=1 shared
//   gate logit in one launch (`Qwen4ExpAffineQMV.trySharedExpertFront`);
// - expert combine: the routed rows' BF16 weighted sum (MLX's sequential
//   reduction order over the 8 slots, `qwen35_a3b_combine_bf16_exact`) and
//   the shared-expert combine `combined + sigmoid(gate) * shared` in one
//   launch, for one or two token rows at the A3B geometry.
//
// Diagnostic only: `DARKBLOOM_QWEN4_MOE_DECODE_FOLDS=0` keeps the separate
// launches.

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

enum Qwen4ExpMoEDecodeFolds {
    static let flag = "DARKBLOOM_QWEN4_MOE_DECODE_FOLDS"

    static func enabled(environment: [String: String] = Qwen4ExpEnvironment.snapshot) -> Bool {
        let raw = environment[flag]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }

    static let enabledByEnvironment = enabled()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// Token rows the tail and combine folds serve: decode and MTP verify
    /// windows below the 64-assignment sort threshold (top-8). Each row's
    /// weighted sum keeps MLX's per-output sequential slot order
    /// (`col_reduce_small` over the 8 slots) at every such width
    /// (`testQwen4CombineMatchesWeightedSumAtVerifyWidths`).
    static let maxRows = 7
    /// Exact multirow calls (`[B, T, H]`, B > 1: decode rows or MTP cohort
    /// verify windows): every fold launch runs each token row on its own
    /// grid slice with the one-token arithmetic, so up to sixteen token rows
    /// keep each request's one-request bits (the sort threshold that bounds
    /// `maxRows` is a one-request window's).
    /// `DARKBLOOM_QWEN4_MULTIROW_MOE_FOLDS=0` keeps `maxRows`.
    static let multirowRows = 16
    static let multirowFolds: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_MOE_FOLDS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Multirow calls keep the router folded into the front at every row
    /// count: every routed threadgroup recomputes its row's softmax and top-8
    /// from the router logits (the same ids and scores as the router's own
    /// launch). On A3B decode rows the fold measured faster than a separate
    /// routing launch at 4-8 rows (plain and MTP, c4 +0.9...+5 %, c8 +0.6...
    /// +2.9 % on short, diverse and long-prompt rows). With
    /// `DARKBLOOM_QWEN4_MULTIROW_MOE_ROUTER_LAUNCH=1` (or `true`, `on`, `yes`)
    /// calls of `routerLaunchRows` or more token rows route in their own
    /// launch (`Qwen4ExpFusedRouter`) and the front takes the selected ids, as
    /// before; `0`, `false`, `off`, `no` keep the fold.
    static let routerLaunchRows = 4
    static let multirowRouterLaunch = routerLaunchRequested(
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_MOE_ROUTER_LAUNCH"])
    /// `1`, `true`, `on`, `yes` (any case, trimmed): the separate routing
    /// launch; anything else (unset, `0`, `false`, `off`, `no`): the fold.
    static func routerLaunchRequested(_ raw: String?) -> Bool {
        let value = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return ["1", "true", "on", "yes"].contains(value)
    }
    /// Multirow calls run the front and tail with rows on grid y and weight
    /// tiles on z, every row's threadgroup of one tile back to back (the
    /// shared expert's and a common expert's tiles read once for the rows).
    /// `DARKBLOOM_QWEN4_MULTIROW_MOE_ROWS_ADJACENT=0` keeps tiles on y.
    static let multirowRowsAdjacent: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MULTIROW_MOE_ROWS_ADJACENT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var rowsAdjacentOverride: Bool?
    static func rowsAdjacent(multirow: Bool) -> Bool {
        multirow && (rowsAdjacentOverride ?? multirowRowsAdjacent)
    }

    /// One-request MoE calls of 2 ... `maxRows` token rows (MTP verify
    /// windows `[1, W, H]`, short prefill / suffix chunks, the MTP head's
    /// first-step catch-up) run the MoE front and tail on the same
    /// rows-adjacent grid, so the shared expert's tiles and an expert two of
    /// the call's tokens chose are read once for the call instead of once per
    /// token (the tiles-on-y grid dispatches each token's tiles after the
    /// previous token's). The rows-adjacent kernels are the same source with
    /// the grid indices swapped, so each token row keeps its one-token decode
    /// bits. `DARKBLOOM_QWEN4_MOE_WINDOW_ROWS_ADJACENT=0` keeps tiles on y.
    static let windowRowsAdjacent: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_WINDOW_ROWS_ADJACENT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var windowRowsAdjacentOverride: Bool?
    /// The MoE front and tail grid: rows adjacent for multirow calls
    /// (`rowsAdjacent`) and for one-request calls of several token rows
    /// (`windowRowsAdjacent`);
    /// one-row calls never take it (the launches need two rows).
    static func moeRowsAdjacent(multirow: Bool) -> Bool {
        multirow
            ? rowsAdjacent(multirow: true)
            : (windowRowsAdjacentOverride ?? windowRowsAdjacent)
    }

    /// Tests only (nil: the environment's choice).
    @TaskLocal static var routerLaunchOverride: Bool?
    static func routesInOwnLaunch(multirow: Bool, tokenRows: Int) -> Bool {
        multirow && multirowFolds && (routerLaunchOverride ?? multirowRouterLaunch)
            && tokenRows >= routerLaunchRows
    }

    /// Rows the folds serve for this call: `multirowRows` for exact multirow
    /// decode rows, `maxRows` otherwise.
    static func rowLimit(multirow: Bool) -> Int {
        multirow && multirowFolds ? multirowRows : maxRows
    }

    /// Per-fold diagnostic switches under the main one:
    /// `DARKBLOOM_QWEN4_MOE_FOLD_FRONT=0`, `DARKBLOOM_QWEN4_MOE_FOLD_COMBINE=0`.
    static let frontEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FOLD_FRONT"] != "0"
    static let combineEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FOLD_COMBINE"] != "0"
    /// `DARKBLOOM_QWEN4_MOE_FOLD_TAIL=0`: keep the down projections and the
    /// combine as separate launches.
    static let tailEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FOLD_TAIL"] != "0"

    /// `DARKBLOOM_QWEN4_MOE_FOLD_ROUTED=0`: the routed gate/up and SwiGLU keep
    /// the stock gather launch and the compiled SwiGLU.
    static let routedEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FOLD_ROUTED"] != "0"
    @TaskLocal static var routedOverride: Bool?

    /// Shared front plus the routed experts' gate/up and SwiGLU in one launch
    /// (`tryMoEFront`), or nil.
    static func moeFront(
        _ x: MLXArray, gate: Linear, up: Linear, sharedGate: Linear,
        switchMLP: SwitchGLU, flatIndices: MLXArray, multirow: Bool = false
    ) -> (
        swiglu: MLXArray, gateLogit: MLXArray, routed: MLXArray,
        down: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int)
    )? {
        guard isEnabled, frontEnabled, routedOverride ?? routedEnabled, x.ndim >= 2,
            flatIndices.ndim == 2, flatIndices.dtype == .uint32
        else { return nil }
        let rows = x.size / x.dim(-1)
        guard flatIndices.dim(0) == rows,
            let g = qmvPacking(gate, rows: rows), let u = qmvPacking(up, rows: rows),
            let l = qmvPacking(sharedGate, rows: rows),
            let banks = switchMLP.qwen4DecodeBanks(flatIndices),
            let front = Qwen4ExpAffineQMV.tryMoEFront(
                x: x, gate: g, up: u, gateLogit: l, routedGateUp: banks.gateUp,
                indices: flatIndices, topK: flatIndices.dim(1),
                rowsAdjacent: moeRowsAdjacent(multirow: multirow))
        else { return nil }
        return (front.swiglu, front.gateLogit, front.routed, banks.down)
    }

    /// `DARKBLOOM_QWEN4_MOE_FOLD_ROUTER=0`: keep the router's softmax/top-8 as
    /// its own launch ahead of the front.
    static let routerFoldEnabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FOLD_ROUTER"] != "0"
    @TaskLocal static var routerFoldOverride: Bool?

    /// The whole one/two-row MoE block after the router GEMV in two launches:
    /// the front (router softmax/top-8 recomputed per routed threadgroup,
    /// routed and shared gate/up/SwiGLU, shared gate logit) and the tail.
    /// Nil where any part is not covered.
    static func routedBlock(
        _ x: MLXArray, routerLogits: MLXArray, gate: Linear, up: Linear, sharedGate: Linear,
        sharedDown: Linear, switchMLP: SwitchGLU, outputShape: [Int], multirow: Bool = false
    ) -> MLXArray? {
        guard isEnabled, frontEnabled, routedOverride ?? routedEnabled,
            routerFoldOverride ?? routerFoldEnabled, tailEnabled, combineEnabled,
            x.ndim >= 2, routerLogits.dtype == .bfloat16, routerLogits.dim(-1) == 256
        else { return nil }
        let rows = x.size / x.dim(-1)
        let limit = rowLimit(multirow: multirow)
        guard (1 ... limit).contains(rows), routerLogits.size == rows * 256,
            let g = qmvPacking(gate, rows: rows), let u = qmvPacking(up, rows: rows),
            let l = qmvPacking(sharedGate, rows: rows),
            let shared = qmvPacking(sharedDown, rows: rows),
            let banks = switchMLP.qwen4DecodeBanks(MLXArray.zeros([rows, 8], dtype: .uint32))
        else { return nil }
        if !multirow, Qwen4ExpStageRepeat.spec == nil,
            let fast = applyMoEFast(
                x: x, routerLogits: routerLogits.reshaped(rows, 256), rows: rows,
                gate: g, up: u, gateLogit: l, shared: shared,
                routedGateUp: banks.gateUp, routedDown: banks.down, outputShape: outputShape)
        {
            return fast
        }
        let frontInput = Qwen4ExpStageRepeat.chained("moe.front", x) {
            Qwen4ExpAffineQMV.tryMoEFrontRouted(
                x: $0, gate: g, up: u, gateLogit: l, routedGateUp: banks.gateUp,
                routerLogits: routerLogits.reshaped(rows, 256),
                rowsAdjacent: moeRowsAdjacent(multirow: multirow))?.routed ?? $0
        }
        guard
            let front = Qwen4ExpAffineQMV.tryMoEFrontRouted(
                x: frontInput, gate: g, up: u, gateLogit: l, routedGateUp: banks.gateUp,
                routerLogits: routerLogits.reshaped(rows, 256),
                rowsAdjacent: moeRowsAdjacent(multirow: multirow))
        else { return nil }
        let tailInput = Qwen4ExpStageRepeat.chained("moe.tail", front.swiglu) {
            Qwen4ExpAffineQMV.tryMoETail(
                sharedX: $0, shared: shared, routedX: front.routed,
                indices: front.ids, routed: banks.down, scores: front.scores,
                gate: front.gateLogit, rows: rows, topK: 8, maxRows: limit,
                rowsAdjacent: moeRowsAdjacent(multirow: multirow)) ?? $0
        }
        guard
            let y = Qwen4ExpAffineQMV.tryMoETail(
                sharedX: tailInput, shared: shared, routedX: front.routed,
                indices: front.ids, routed: banks.down, scores: front.scores,
                gate: front.gateLogit, rows: rows, topK: 8, maxRows: limit,
                rowsAdjacent: moeRowsAdjacent(multirow: multirow))
        else { return nil }
        return y.reshaped(outputShape)
    }

    /// `tryMoETail` with routed activations from `moeFront`, or nil.
    static func tail(
        swiglu: MLXArray, sharedDown: Linear, routed: MLXArray,
        down: (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int),
        flatIndices: MLXArray, weights: MLXArray, gateLogit: MLXArray, outputShape: [Int],
        multirow: Bool = false
    ) -> MLXArray? {
        guard isEnabled, tailEnabled, combineEnabled, flatIndices.ndim == 2,
            flatIndices.dim(1) == 8, flatIndices.dtype == .uint32
        else { return nil }
        let rows = flatIndices.dim(0)
        let limit = rowLimit(multirow: multirow)
        guard (1 ... limit).contains(rows), let shared = qmvPacking(sharedDown, rows: rows),
            let y = Qwen4ExpAffineQMV.tryMoETail(
                sharedX: swiglu, shared: shared, routedX: routed,
                indices: flatIndices, routed: down, scores: weights, gate: gateLogit,
                rows: rows, topK: 8, maxRows: limit,
                rowsAdjacent: moeRowsAdjacent(multirow: multirow))
        else { return nil }
        return y.reshaped(outputShape)
    }

    /// The shared down projection, the routed down projections, the weighted
    /// sum and the shared combine in one launch (`tryMoETail`) for one or two
    /// token rows; nil otherwise.
    static func tail(
        swiglu: MLXArray, sharedDown: Linear, switchMLP: SwitchGLU, flatX: MLXArray,
        flatIndices: MLXArray, weights: MLXArray, gateLogit: MLXArray, outputShape: [Int]
    ) -> MLXArray? {
        guard isEnabled, tailEnabled, combineEnabled, flatIndices.ndim == 2,
            flatIndices.dim(1) == 8, flatIndices.dtype == .uint32
        else { return nil }
        let rows = flatIndices.dim(0)
        guard (1 ... maxRows).contains(rows), let shared = qmvPacking(sharedDown, rows: rows),
            let routed = switchMLP.qwen4UnsortedActivatedRows(flatX, flatIndices),
            let y = Qwen4ExpAffineQMV.tryMoETail(
                sharedX: swiglu, shared: shared, routedX: routed.activated,
                indices: flatIndices, routed: routed.down, scores: weights, gate: gateLogit,
                rows: rows, topK: 8)
        else { return nil }
        return y.reshaped(outputShape)
    }

    typealias Packed = (
        weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int
    )

    /// The projection's packing when `Qwen4ExpAffineQMM.apply` would take
    /// the dense QMV for `rows` vectors (exact `QuantizedLinear`, affine, no
    /// bias, below the QMM token floor); nil otherwise.
    static func qmvPacking(_ linear: Linear, rows: Int) -> Packed? {
        guard let quantized = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: quantized)) == ObjectIdentifier(QuantizedLinear.self),
            quantized.bias == nil, quantized.mode == .affine,
            let biases = quantized.biases,
            Qwen4ExpAffineQMM.isEnabled(),
            rows < Qwen4ExpAffineQMM.tokenFloor(bits: quantized.bits)
        else { return nil }
        return (quantized.weight, quantized.scales, biases, quantized.bits, quantized.groupSize)
    }

    /// `(silu(x Wg^T) * x Wu^T, x Wsg^T)` in one launch, or nil.
    static func sharedExpertFront(
        _ x: MLXArray, gate: Linear, up: Linear, sharedGate: Linear
    ) -> (swiglu: MLXArray, gateLogit: MLXArray)? {
        guard isEnabled, frontEnabled, x.ndim >= 2 else { return nil }
        let rows = x.size / x.dim(-1)
        guard let g = qmvPacking(gate, rows: rows), let u = qmvPacking(up, rows: rows),
            let l = qmvPacking(sharedGate, rows: rows),
            let front = Qwen4ExpAffineQMV.trySharedExpertFront(
                x: x, gate: g, up: u, gateLogit: l),
            let logit = front.gateLogit
        else { return nil }
        return (front.swiglu, logit)
    }

    /// `sharedExpertCombine(weightedExpertSum(routed, scores), gate, shared)`
    /// in one launch for `routed [rows, 8, 2048]`, rows 1 or 2; nil otherwise.
    static func combine(
        routed: MLXArray, scores: MLXArray, sharedGate: MLXArray, shared: MLXArray,
        outputShape: [Int]
    ) -> MLXArray? {
        guard isEnabled, combineEnabled, routed.ndim == 3, routed.dim(1) == 8,
            routed.dim(2) == 2_048,
            routed.dtype == .bfloat16, scores.dtype == .bfloat16,
            sharedGate.dtype == .bfloat16, shared.dtype == .bfloat16
        else { return nil }
        let rows = routed.dim(0)
        guard (1 ... maxRows).contains(rows), scores.size == rows * 8, sharedGate.size == rows,
            shared.size == rows * 2_048
        else { return nil }
        let output = combineKernel(
            [routed, scores, sharedGate, shared],
            grid: (rows * 2_048, 1, 1),
            threadGroup: (rows == 1 ? 128 : 64, 1, 1),
            outputShapes: [[rows, 2_048]],
            outputDTypes: [.bfloat16])[0]
        return output.reshaped(outputShape)
    }

    private static let combineKernel = MLXFast.metalKernel(
        name: "qwen4_a3b_combine_shared_bf16_exact",
        inputNames: ["routed", "scores", "gate", "shared"],
        outputNames: ["combined"],
        source: """
            constexpr int TOPK = 8;
            constexpr int HIDDEN = 2048;
            uint output_index = thread_position_in_grid.x;
            uint row = output_index / HIDDEN;
            uint column = output_index - row * HIDDEN;
            bfloat accumulator = bfloat(0.0f);
            _Pragma("unroll")
            for (int expert = 0; expert < TOPK; ++expert) {
                uint routed_index = (row * TOPK + uint(expert)) * HIDDEN + column;
                uint score_index = row * TOPK + uint(expert);
                bfloat product = bfloat(
                    float(routed[routed_index]) * float(scores[score_index]));
                accumulator = bfloat(float(accumulator) + float(product));
            }
            const bfloat g = gate[row];
            const bfloat s = Qwen4CombineSigmoid()(g);
            const bfloat weighted = s * shared[output_index];
            combined[output_index] = accumulator + weighted;
            """,
        header: """
            struct Qwen4CombineSigmoid {
              template <typename U>
              U operator()(U x) thread {
                auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                return (x < 0) ? y : 1 - y;
              }
            };
            """,
        ensureRowContiguous: true)
}

/// The Qwen4 sparse-attention layer's query, key, value and indexer
/// projections of one decode / verify input in one launch
/// (`Qwen4ExpAffineQMV.tryMulti`: each projection's rows run the dense QMV
/// kernel's own per-row loop). Diagnostic only:
/// `DARKBLOOM_QWEN4_QSA_PROJECTION_FOLD=0` keeps four launches.
enum Qwen4ExpQSAProjectionFold {
    static let enabled =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_QSA_PROJECTION_FOLD"] != "0"
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabled }

    /// `rowsAdjacent`: several requests' rows (exact multirow). Two to eight
    /// rows take the grouped tile (`Qwen4ExpAffineQMV.multiGrouped`); past
    /// it (cohort verify windows of more than eight token rows, or with the
    /// grouped tile off) every row's threadgroup of one weight tile runs back
    /// to back (`Qwen4ExpMoEDecodeFolds.rowsAdjacent`).
    /// `tile`: the table's rows (3 ... 8) on the exact multi-projection tile
    /// (`Qwen4ExpTileQMV`, the `qwen4_moe` QSA banks); false keeps today's
    /// routes.
    static func project(
        _ x: MLXArray, _ linears: [Linear], rowsAdjacent: Bool = false, tile: Bool = false
    ) -> [MLXArray]? {
        guard isEnabled, x.ndim >= 2, x.dtype == .bfloat16 else { return nil }
        let rows = x.size / x.dim(-1)
        var packed: [Qwen4ExpMoEDecodeFolds.Packed] = []
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: rows) else {
                return nil
            }
            packed.append(p)
        }
        return Qwen4ExpAffineQMV.tryMulti(
            x: x, projections: packed,
            rowsAdjacent: Qwen4ExpMoEDecodeFolds.rowsAdjacent(multirow: rowsAdjacent),
            tile: tile ? true : nil)
    }

    /// Load-time self-check of the fold's tile kinds for these projections
    /// (`Qwen4ExpTileQMV.preCheckFold`); (0, 0) when they do not fold.
    static func preCheckTiles(_ linears: [Linear]) -> (checked: Int, failed: Int) {
        guard isEnabled else { return (0, 0) }
        var packed: [Qwen4ExpMoEDecodeFolds.Packed] = []
        for linear in linears {
            guard let p = Qwen4ExpMoEDecodeFolds.qmvPacking(linear, rows: 2) else { return (0, 0) }
            packed.append(p)
        }
        return Qwen4ExpAffineQMV.preCheckFoldTiles(projections: packed)
    }
}

// MARK: - Fast MoE Front + Tail (`qwen4_moe`)

extension Qwen4ExpMoEDecodeFolds {
    static let fastFlag = "MLXFAST_QWEN4_MOE_FAST"
    static let fastEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[fastFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    @TaskLocal static var fastOverride: Bool?

    struct FastKind: Hashable {
        let kSize: Int
        let sharedN: Int
        let intermediate: Int
        let outputN: Int
    }

    private struct FrontLaunchKey: Hashable {
        let dtype: DType
        let rows: Int
        let kSize: Int
        let sharedN: Int
        let logitN: Int
        let intermediate: Int
        let gateBits: Int
        let gateGS: Int
        let gateLogitBits: Int
        let gateLogitGS: Int
        let routedBits: Int
        let routedGS: Int
    }

    private struct TailLaunchKey: Hashable {
        let dtype: DType
        let rows: Int
        let intermediate: Int
        let outputN: Int
        let sharedBits: Int
        let sharedGS: Int
        let routedBits: Int
        let routedGS: Int
    }

    private static let fastLock = NSLock()
    nonisolated(unsafe) private static var fastVerdicts: [FastKind: Bool] = [:]
    nonisolated(unsafe) private static var frontLaunchCache:
        [FrontLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var tailLaunchCache:
        [TailLaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    private static let launchCacheLimit = 64

    static func fastVerdict(_ kind: FastKind) -> Bool? {
        fastLock.withLock { fastVerdicts[kind] }
    }

    static func applyMoEFast(
        x: MLXArray,
        routerLogits: MLXArray,
        rows: Int,
        gate: Packed,
        up: Packed,
        gateLogit: Packed,
        shared: Packed,
        routedGateUp: Packed,
        routedDown: Packed,
        outputShape: [Int]
    ) -> MLXArray? {
        guard fastEnabled, fastOverride != false,
            enabledOverride == nil, routedOverride == nil, routerFoldOverride == nil,
            rowsAdjacentOverride == nil, windowRowsAdjacentOverride == nil,
            Qwen4ExpAffineQMV.isEnabled(),
            Qwen4ExpAffineQMV.frontSplitOverride == nil,
            Qwen4ExpAffineQMV.frontPairedOverride == nil,
            Qwen4ExpAffineQMV.tailParallelOverride == nil,
            Qwen4ExpAffineQMV.tailLaneCombineOverride == nil,
            Device.defaultDevice().deviceType == .gpu,
            (1 ... 4).contains(rows), x.dtype == .bfloat16, routerLogits.dtype == .bfloat16,
            gate.bits == 8, gate.groupSize == 128,
            up.bits == 8, up.groupSize == 128,
            gateLogit.bits == 8, gateLogit.groupSize == 64,
            shared.bits == 8, shared.groupSize == 128,
            routedGateUp.bits == 4, routedGateUp.groupSize == 64,
            routedDown.bits == 4, routedDown.groupSize == 64,
            gate.weight.dtype == .uint32, up.weight.dtype == .uint32,
            gateLogit.weight.dtype == .uint32, shared.weight.dtype == .uint32,
            routedGateUp.weight.dtype == .uint32, routedDown.weight.dtype == .uint32,
            gate.scales.dtype == .bfloat16, gate.biases.dtype == .bfloat16,
            up.scales.dtype == .bfloat16, up.biases.dtype == .bfloat16,
            gateLogit.scales.dtype == .bfloat16, gateLogit.biases.dtype == .bfloat16,
            shared.scales.dtype == .bfloat16, shared.biases.dtype == .bfloat16,
            routedGateUp.scales.dtype == .bfloat16, routedGateUp.biases.dtype == .bfloat16,
            routedDown.scales.dtype == .bfloat16, routedDown.biases.dtype == .bfloat16
        else { return nil }

        let kSize = gate.scales.dim(1) * gate.groupSize
        let sharedN = gate.weight.dim(0)
        let logitN = gateLogit.weight.dim(0)
        let intermediate = routedGateUp.weight.dim(1) / 2
        let outputN = shared.weight.dim(0)
        let experts = routedGateUp.weight.dim(0)
        guard kSize == 2_048, sharedN == 512, logitN == 1, intermediate == 512, outputN == 2_048,
            experts == 256,
            x.size == rows * kSize, routerLogits.shape == [rows, 256],
            gate.weight.shape == [sharedN, kSize * 8 / 32],
            up.weight.shape == gate.weight.shape,
            gate.scales.shape == [sharedN, kSize / 128],
            gate.biases.shape == gate.scales.shape,
            up.scales.shape == gate.scales.shape,
            up.biases.shape == gate.scales.shape,
            gateLogit.weight.shape == [logitN, kSize * 8 / 32],
            gateLogit.scales.shape == [logitN, kSize / 64],
            gateLogit.biases.shape == gateLogit.scales.shape,
            routedGateUp.weight.shape == [experts, 2 * intermediate, kSize * 4 / 32],
            routedGateUp.scales.shape == [experts, 2 * intermediate, kSize / 64],
            routedGateUp.biases.shape == routedGateUp.scales.shape,
            shared.weight.shape == [outputN, intermediate * 8 / 32],
            shared.scales.shape == [outputN, intermediate / 128],
            shared.biases.shape == shared.scales.shape,
            routedDown.weight.shape == [experts, outputN, intermediate * 4 / 32],
            routedDown.scales.shape == [experts, outputN, intermediate / 64],
            routedDown.biases.shape == routedDown.scales.shape,
            Qwen4ExpAffineQMV.matchesDecodeGeometry(
                tokens: rows, inputDim: kSize, outputDim: sharedN, bits: gate.bits,
                groupSize: gate.groupSize),
            Qwen4ExpAffineQMV.matchesDecodeGeometry(
                tokens: rows, inputDim: kSize, outputDim: logitN, bits: gateLogit.bits,
                groupSize: gateLogit.groupSize),
            Qwen4ExpAffineQMV.matchesDecodeGeometry(
                tokens: rows, inputDim: intermediate, outputDim: outputN, bits: shared.bits,
                groupSize: shared.groupSize),
            Qwen4ExpAffineQMV.matchesDecodeGeometry(
                tokens: 1, inputDim: intermediate, outputDim: outputN, bits: routedDown.bits,
                groupSize: routedDown.groupSize)
        else { return nil }

        let kind = FastKind(
            kSize: kSize, sharedN: sharedN, intermediate: intermediate, outputN: outputN)
        if fastOverride != true {
            guard fastVerdict(kind) == true else { return nil }
        }

        let sharedTiles = sharedN / 8
        let routedTiles = intermediate / 8
        let totalTiles = sharedTiles + 1 + rows * 8 * routedTiles
        let frontKey = FrontLaunchKey(
            dtype: x.dtype, rows: rows, kSize: kSize, sharedN: sharedN, logitN: logitN,
            intermediate: intermediate, gateBits: gate.bits, gateGS: gate.groupSize,
            gateLogitBits: gateLogit.bits, gateLogitGS: gateLogit.groupSize,
            routedBits: routedGateUp.bits, routedGS: routedGateUp.groupSize)
        let frontLaunch = fastLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let cached = frontLaunchCache[frontKey] { return cached }
            let built = fastMoEFrontKernel.prepare(
                template: [
                    ("T", x.dtype), ("K_SIZE", kSize), ("N_SIZE", sharedN),
                    ("BITS", gate.bits), ("GS", gate.groupSize),
                    ("BITS2", gateLogit.bits), ("GS2", gateLogit.groupSize), ("N2_SIZE", logitN),
                    ("BITS_R", routedGateUp.bits), ("GS_R", routedGateUp.groupSize),
                    ("I_SIZE", intermediate), ("TOPK", 8),
                ],
                grid: (32, 4 * totalTiles, 1),
                threadGroup: (32, 4, 1),
                outputShapes: [
                    [rows, sharedN], [rows, logitN], [rows * 8, intermediate], [rows, 8], [rows, 8],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .uint32, .bfloat16])
            if frontLaunchCache.count < launchCacheLimit { frontLaunchCache[frontKey] = built }
            return built
        }
        let frontOut = frontLaunch([
            x.reshaped(rows, kSize),
            gate.weight, gate.scales, gate.biases,
            up.weight, up.scales, up.biases,
            gateLogit.weight, gateLogit.scales, gateLogit.biases,
            routedGateUp.weight, routedGateUp.scales, routedGateUp.biases,
            routerLogits,
        ])

        let tailKey = TailLaunchKey(
            dtype: x.dtype, rows: rows, intermediate: intermediate, outputN: outputN,
            sharedBits: shared.bits, sharedGS: shared.groupSize,
            routedBits: routedDown.bits, routedGS: routedDown.groupSize)
        let tailLaunch = fastLock.withLock { () -> MLXFast.MLXFastKernel.Launch in
            if let cached = tailLaunchCache[tailKey] { return cached }
            let built = fastMoETailKernel.prepare(
                template: [
                    ("T", x.dtype), ("K_SIZE", intermediate), ("N_SIZE", outputN),
                    ("TOPK", 8),
                    ("BITS_S", shared.bits), ("GS_S", shared.groupSize),
                    ("BITS_R", routedDown.bits), ("GS_R", routedDown.groupSize),
                ],
                grid: (32, 9, outputN / 4),
                threadGroup: (32, 9, 1),
                outputShapes: [[rows, outputN]],
                outputDTypes: [.bfloat16])
            if tailLaunchCache.count < launchCacheLimit { tailLaunchCache[tailKey] = built }
            return built
        }
        let tailOut = tailLaunch([
            frontOut[0], shared.weight, shared.scales, shared.biases,
            frontOut[2], frontOut[3],
            routedDown.weight, routedDown.scales, routedDown.biases,
            frontOut[4], frontOut[1],
        ])

        return tailOut[0].reshaped(outputShape)
    }

    static func preCheckFast(
        gate: Linear, up: Linear, sharedGate: Linear, sharedDown: Linear, switchMLP: SwitchGLU
    ) -> (checked: Int, failed: Int) {
        guard isEnabled, frontEnabled, routedEnabled, routerFoldEnabled, tailEnabled,
            combineEnabled, fastEnabled, Device.defaultDevice().deviceType == .gpu
        else { return (0, 0) }
        guard let g = qmvPacking(gate, rows: 1), qmvPacking(up, rows: 1) != nil,
            qmvPacking(sharedGate, rows: 1) != nil, let shared = qmvPacking(sharedDown, rows: 1),
            let banks = switchMLP.qwen4DecodeBanks(MLXArray.zeros([1, 8], dtype: .uint32))
        else { return (0, 0) }
        let kSize = g.scales.dim(1) * g.groupSize
        let sharedN = g.weight.dim(0)
        let intermediate = banks.gateUp.weight.dim(1) / 2
        let outputN = shared.weight.dim(0)
        let kind = FastKind(
            kSize: kSize, sharedN: sharedN, intermediate: intermediate, outputN: outputN)

        var checked = 0
        var failed = 0
        var allOk = true
        for rows in [1, 2, 3, 4] {
            let seed = UInt64(9_300 + rows)
            let x = (MLXRandom.normal([1, rows, kSize], key: MLXRandom.key(seed)) * 0.8)
                .asType(.bfloat16)
            let routerLogits: MLXArray
            if rows == 2 {
                let r0 = (MLXRandom.normal([1, 1, 256], key: MLXRandom.key(seed + 1)) * 1.5)
                    .asType(.bfloat16)
                routerLogits = concatenated([r0, r0], axis: 1)
            } else if rows == 4 {
                let r0 = (MLXRandom.normal([1, 1, 256], key: MLXRandom.key(seed + 1)) * 1.5)
                    .asType(.bfloat16)
                let r23 = (MLXRandom.normal([1, 2, 256], key: MLXRandom.key(seed + 2)) * 1.5)
                    .asType(.bfloat16)
                routerLogits = concatenated([r0, r0, r23], axis: 1)
            } else {
                routerLogits = (MLXRandom.normal([1, rows, 256], key: MLXRandom.key(seed + 1)) * 1.5)
                    .asType(.bfloat16)
            }
            guard
                let fastOut = $fastOverride.withValue(true, operation: {
                    routedBlock(
                        x, routerLogits: routerLogits, gate: gate, up: up, sharedGate: sharedGate,
                        sharedDown: sharedDown, switchMLP: switchMLP, outputShape: x.shape)
                }),
                let refOut = $fastOverride.withValue(false, operation: {
                    routedBlock(
                        x, routerLogits: routerLogits, gate: gate, up: up, sharedGate: sharedGate,
                        sharedDown: sharedDown, switchMLP: switchMLP, outputShape: x.shape)
                })
            else {
                allOk = false
                continue
            }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(fastOut, refOut)
            checked += 1
            let diff = notEqual(fastOut.view(dtype: .uint16), refOut.view(dtype: .uint16))
                .asType(.int32).sum().item(Int.self)
            if diff != 0 {
                failed += 1
                allOk = false
            }
        }
        if checked != 4 { allOk = false }
        fastLock.withLock { fastVerdicts[kind] = allOk }
        return (checked, failed)
    }

    private static let fastMoEFrontKernel = MLXFast.metalKernel(
        name: "qwen4_moe_front_routed_fast",
        inputNames: [
            "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l",
            "w_r", "s_r", "b_r", "logits",
        ],
        outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
        source: qwen4MoEFrontFastSource,
        header: qwen4MoEFastHeader,
        ensureRowContiguous: true)

    private static let fastMoETailKernel = MLXFast.metalKernel(
        name: "qwen4_moe_tail_parallel_fast",
        inputNames: ["xs", "w_s", "s_s", "b_s", "xr", "idx", "w_r", "s_r", "b_r", "scores", "gate"],
        outputNames: ["y"],
        source: qwen4MoETailFastSource,
        header: qwen4MoEFastHeader,
        ensureRowContiguous: true)
}

private let qwen4MoEFastHeader = """
    using namespace metal;

    struct Qwen4MoEFastSigmoid {
        template <typename U>
        U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
        }
    };

    template <typename T>
    inline float moe_load_vec8(const device T* xp, thread float* xt) {
        const device metal::vec<T, 4>* vp = (const device metal::vec<T, 4>*)xp;
        const metal::vec<T, 4> x0 = vp[0];
        const metal::vec<T, 4> x1 = vp[1];
        float sum = 0.0f;
        sum += float(x0[0]); xt[0] = float(x0[0]);
        sum += float(x0[1]); xt[1] = float(x0[1]);
        sum += float(x0[2]); xt[2] = float(x0[2]);
        sum += float(x0[3]); xt[3] = float(x0[3]);
        sum += float(x1[0]); xt[4] = float(x1[0]);
        sum += float(x1[1]); xt[5] = float(x1[1]);
        sum += float(x1[2]); xt[6] = float(x1[2]);
        sum += float(x1[3]); xt[7] = float(x1[3]);
        return sum;
    }

    inline float moe_qdot_8_uint2(
        uint2 w2, const thread float* xt, float scale, float bias, float sum) {
        float accum = 0.0f;
        accum += xt[0] * float(w2.x & 0xffu);
        accum += xt[1] * float((w2.x >> 8) & 0xffu);
        accum += xt[2] * float((w2.x >> 16) & 0xffu);
        accum += xt[3] * float((w2.x >> 24) & 0xffu);
        accum += xt[4] * float(w2.y & 0xffu);
        accum += xt[5] * float((w2.y >> 8) & 0xffu);
        accum += xt[6] * float((w2.y >> 16) & 0xffu);
        accum += xt[7] * float((w2.y >> 24) & 0xffu);
        return scale * accum + sum * bias;
    }

    inline float moe_qdot_4_uint2(
        uint2 w2, const thread float* xt, float scale, float bias, float sum) {
        const ushort s0 = ushort(w2.x & 0xffffu);
        const ushort s1 = ushort(w2.x >> 16);
        const ushort s2 = ushort(w2.y & 0xffffu);
        const ushort s3 = ushort(w2.y >> 16);
        float accum = 0.0f;
        accum += (((xt[0] * float(s0 & 0x000fu) + xt[1] * float(s0 & 0x00f0u))
                   + xt[2] * float(s0 & 0x0f00u)) + xt[3] * float(s0 & 0xf000u));
        accum += (((xt[4] * float(s1 & 0x000fu) + xt[5] * float(s1 & 0x00f0u))
                   + xt[6] * float(s1 & 0x0f00u)) + xt[7] * float(s1 & 0xf000u));
        accum += (((xt[8] * float(s2 & 0x000fu) + xt[9] * float(s2 & 0x00f0u))
                   + xt[10] * float(s2 & 0x0f00u)) + xt[11] * float(s2 & 0xf000u));
        accum += (((xt[12] * float(s3 & 0x000fu) + xt[13] * float(s3 & 0x00f0u))
                   + xt[14] * float(s3 & 0x0f00u)) + xt[15] * float(s3 & 0xf000u));
        return scale * accum + sum * bias;
    }

    template <typename T>
    inline float moe_stock_load_vec16_b4(const device T* xp, thread float* xt) {
        const device metal::vec<T, 4>* vp = (const device metal::vec<T, 4>*)xp;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const metal::vec<T, 4> v = vp[i];
            sum += ((float(v[0]) + float(v[1])) + float(v[2])) + float(v[3]);
            xt[4 * i] = float(v[0]);
            xt[4 * i + 1] = float(v[1]) / 16.0f;
            xt[4 * i + 2] = float(v[2]) / 256.0f;
            xt[4 * i + 3] = float(v[3]) / 4096.0f;
        }
        return sum;
    }

    template <typename T>
    inline float moe_qmv_load_vec16_b4(const device T* xp, thread float* xt) {
        const device metal::vec<T, 4>* vp = (const device metal::vec<T, 4>*)xp;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const metal::vec<T, 4> v = vp[i];
            sum += ((v[0] + v[1]) + v[2]) + v[3];
            xt[4 * i] = float(v[0]);
            xt[4 * i + 1] = float(v[1]) / 16.0f;
            xt[4 * i + 2] = float(v[2]) / 256.0f;
            xt[4 * i + 3] = float(v[3]) / 4096.0f;
        }
        return sum;
    }

    template <typename T, int N_SIZE, int K_SIZE, int GS, int TC_CAP>
    inline void moe_shared_front_run(
        int rows,
        const device T* x,
        const device uint32_t* w_g, const device T* s_g, const device T* b_g,
        const device uint32_t* w_u, const device T* s_u, const device T* b_u,
        device T* y,
        threadgroup T* split_up,
        uint tg, uint sg, uint lane) {
        constexpr int IN_VEC_W = K_SIZE;
        constexpr int IN_VEC_G = K_SIZE / GS;
        constexpr int SCALE_STEP = GS / 8;
        const int out_row = int(tg) * 8 + (int(sg) / 2) * 4;
        const bool is_up = (sg & 1u) != 0u;
        const device uint32_t* w = is_up ? w_u : w_g;
        const device T* s_ptr = is_up ? s_u : s_g;
        const device T* b_ptr = is_up ? b_u : b_g;
        for (int b0 = 0; b0 < rows; b0 += TC_CAP) {
            const int chunk = (TC_CAP == 1) ? 1 : metal::min(TC_CAP, rows - b0);
            float acc[TC_CAP][4];
            for (int b = 0; b < chunk; ++b) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    acc[b][r] = 0.0f;
                }
            }
            for (int k = 0; k < K_SIZE; k += 256) {
                const device uint8_t* wp =
                    (const device uint8_t*)w + size_t(out_row) * IN_VEC_W + int(lane) * 8 + k;
                const device T* sp = s_ptr + out_row * IN_VEC_G + int(lane) / SCALE_STEP + k / GS;
                const device T* bp = b_ptr + out_row * IN_VEC_G + int(lane) / SCALE_STEP + k / GS;
                uint2 w2[4];
                float sc[4];
                float bi[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    w2[r] = *(const device uint2*)(wp + size_t(r) * IN_VEC_W);
                    sc[r] = float(sp[r * IN_VEC_G]);
                    bi[r] = float(bp[r * IN_VEC_G]);
                }
                for (int b = 0; b < chunk; ++b) {
                    float xv[8];
                    const float sum = moe_load_vec8(
                        x + size_t(b0 + b) * K_SIZE + k + int(lane) * 8, xv);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        acc[b][r] += moe_qdot_8_uint2(w2[r], xv, sc[r], bi[r], sum);
                    }
                }
            }
            if (is_up) {
                for (int b = 0; b < chunk; ++b) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const T u = T(simd_sum(acc[b][r]));
                        if (lane == 0) {
                            split_up[b * 8 + (int(sg) / 2) * 4 + r] = u;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!is_up) {
                for (int b = 0; b < chunk; ++b) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const T g = T(simd_sum(acc[b][r]));
                        const T u = split_up[b * 8 + (int(sg) / 2) * 4 + r];
                        if (lane == 0) {
                            const T s = Qwen4MoEFastSigmoid()(g);
                            const T a = g * s;
                            y[size_t(b0 + b) * N_SIZE + out_row + r] = a * u;
                        }
                    }
                }
            }
            if (b0 + TC_CAP < rows) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    template <typename T, int N_SIZE, int K_SIZE, int GS_S, int GS_R, int TC_CAP, typename GatePtr>
    inline void moe_tail_run(
        int rows,
        const device T* xs, const device uint32_t* w_s, const device T* s_s, const device T* b_s,
        const device T* xr, const device uint* idx,
        const device uint32_t* w_r, const device T* s_r, const device T* b_r,
        const device T* scores, GatePtr gate,
        device T* y,
        threadgroup T* routed_tg,
        threadgroup T* shared_tg,
        uint quad, uint sg, uint lane) {
        const int out_row = int(quad) * 4;
        if (int(sg) < 8) {
            const int k = int(sg);
            constexpr int ROW_W = K_SIZE / 2;
            constexpr int ROW_G = K_SIZE / GS_R;
            constexpr size_t EXPERT_W_BYTES = size_t(N_SIZE) * size_t(ROW_W);
            constexpr size_t EXPERT_G = size_t(N_SIZE) * size_t(ROW_G);
            uint cached_expert = 0xffffffffu;
            uint2 cw[4];
            float cs[4];
            float cb[4];
            for (int t = 0; t < rows; ++t) {
                const int slot = t * 8 + k;
                const uint expert = idx[slot];
                if (expert != cached_expert) {
                    const device uint8_t* ws = (const device uint8_t*)w_r
                        + size_t(expert) * EXPERT_W_BYTES
                        + size_t(out_row) * ROW_W + int(lane) * 8;
                    const device T* sc = s_r + size_t(expert) * EXPERT_G
                        + size_t(out_row) * ROW_G + int(lane) / (GS_R / 16);
                    const device T* bs = b_r + size_t(expert) * EXPERT_G
                        + size_t(out_row) * ROW_G + int(lane) / (GS_R / 16);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        cw[r] = *(const device uint2*)(ws + size_t(r) * ROW_W);
                        cs[r] = float(sc[r * ROW_G]);
                        cb[r] = float(bs[r * ROW_G]);
                    }
                    cached_expert = expert;
                }
                float xv[16];
                const float sum = moe_qmv_load_vec16_b4(
                    xr + size_t(slot) * K_SIZE + int(lane) * 16, xv);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float rr = moe_qdot_4_uint2(cw[r], xv, cs[r], cb[r], sum);
                    const T routed_v = T(simd_sum(rr));
                    if (lane == 0) {
                        routed_tg[slot * 4 + r] = routed_v;
                    }
                }
            }
        } else {
            constexpr int IN_VEC_W = K_SIZE;
            constexpr int IN_VEC_G = K_SIZE / GS_S;
            constexpr int SCALE_STEP = GS_S / 8;
            for (int t0 = 0; t0 < rows; t0 += TC_CAP) {
                const int chunk = (TC_CAP == 1) ? 1 : metal::min(TC_CAP, rows - t0);
                float sh[TC_CAP][4];
                for (int t = 0; t < chunk; ++t) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        sh[t][r] = 0.0f;
                    }
                }
                for (int k = 0; k < K_SIZE; k += 256) {
                    const device uint8_t* ws = (const device uint8_t*)w_s
                        + size_t(out_row) * IN_VEC_W + int(lane) * 8 + k;
                    const device T* sc = s_s + out_row * IN_VEC_G + int(lane) / SCALE_STEP + k / GS_S;
                    const device T* bs = b_s + out_row * IN_VEC_G + int(lane) / SCALE_STEP + k / GS_S;
                    uint2 w2[4];
                    float sv[4];
                    float bv[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        w2[r] = *(const device uint2*)(ws + size_t(r) * IN_VEC_W);
                        sv[r] = float(sc[r * IN_VEC_G]);
                        bv[r] = float(bs[r * IN_VEC_G]);
                    }
                    for (int t = 0; t < chunk; ++t) {
                        float xv[8];
                        const float sum = moe_load_vec8(
                            xs + size_t(t0 + t) * K_SIZE + k + int(lane) * 8, xv);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            sh[t][r] += moe_qdot_8_uint2(w2[r], xv, sv[r], bv[r], sum);
                        }
                    }
                }
                for (int t = 0; t < chunk; ++t) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const T shared_v = T(simd_sum(sh[t][r]));
                        if (lane == 0) {
                            shared_tg[(t0 + t) * 4 + r] = shared_v;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint tid = sg * 32 + lane;
        if (tid >= uint(rows * 4)) return;
        const int t = int(tid) / 4;
        const int row = int(tid) % 4;
        T acc = T(0.0f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const T score = scores[t * 8 + k];
            const T product = T(float(routed_tg[(t * 8 + k) * 4 + row]) * float(score));
            acc = T(float(acc) + float(product));
        }
        const T g = gate[t];
        const T s = Qwen4MoEFastSigmoid()(g);
        const T weighted = s * shared_tg[t * 4 + row];
        y[size_t(t) * N_SIZE + out_row + row] = acc + weighted;
    }
    """

private let qwen4MoEFrontFastSource = """
    constexpr int SHARED_TILES = N_SIZE / 8;
    constexpr int ROUTED_TILES = I_SIZE / 8;
    const int rows = int(logits_shape[0]);
    const uint tg = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup T split_up[64];
    threadgroup uint tg_expert[1];

    if (int(tg) < SHARED_TILES) {
        if (rows == 1) {
            moe_shared_front_run<T, N_SIZE, K_SIZE, GS, 1>(
                1, x, w_g, s_g, b_g, w_u, s_u, b_u, y, split_up, tg, sg, lane);
        } else if (rows == 2) {
            moe_shared_front_run<T, N_SIZE, K_SIZE, GS, 2>(
                2, x, w_g, s_g, b_g, w_u, s_u, b_u, y, split_up, tg, sg, lane);
        } else if (rows == 3) {
            moe_shared_front_run<T, N_SIZE, K_SIZE, GS, 3>(
                3, x, w_g, s_g, b_g, w_u, s_u, b_u, y, split_up, tg, sg, lane);
        } else if (rows == 4) {
            moe_shared_front_run<T, N_SIZE, K_SIZE, GS, 4>(
                4, x, w_g, s_g, b_g, w_u, s_u, b_u, y, split_up, tg, sg, lane);
        } else {
            moe_shared_front_run<T, N_SIZE, K_SIZE, GS, 8>(
                rows, x, w_g, s_g, b_g, w_u, s_u, b_u, y, split_up, tg, sg, lane);
        }
        return;
    }

    if (int(tg) == SHARED_TILES) {
        if (sg != 0) return;
        constexpr int IN_VEC_W = K_SIZE;
        constexpr int IN_VEC_G = K_SIZE / GS2;
        constexpr int SCALE_STEP = GS2 / 8;
        for (int b0 = 0; b0 < rows; b0 += 8) {
            const int chunk = metal::min(8, rows - b0);
            float logit[8];
            for (int b = 0; b < chunk; ++b) {
                logit[b] = 0.0f;
            }
            for (int k = 0; k < K_SIZE; k += 256) {
                const uint2 w2 = *(const device uint2*)((const device uint8_t*)w_l + int(lane) * 8 + k);
                const float sc = float(s_l[int(lane) / SCALE_STEP + k / GS2]);
                const float bi = float(b_l[int(lane) / SCALE_STEP + k / GS2]);
                for (int b = 0; b < chunk; ++b) {
                    float xv[8];
                    const float sum = moe_load_vec8(
                        x + size_t(b0 + b) * K_SIZE + k + int(lane) * 8, xv);
                    logit[b] += moe_qdot_8_uint2(w2, xv, sc, bi, sum);
                }
            }
            for (int b = 0; b < chunk; ++b) {
                const float r = simd_sum(logit[b]);
                if (lane == 0) {
                    yl[size_t(b0 + b) * N2_SIZE] = T(r);
                }
            }
        }
        return;
    }

    const int rt = int(tg) - SHARED_TILES - 1;
    const int t = (rows == 1) ? rt : (rt / rows);
    const int b_idx = (rows == 1) ? 0 : (rt % rows);
    const int k = t / ROUTED_TILES;
    const int r_tile = t % ROUTED_TILES;
    const int slot = b_idx * TOPK + k;
    const device T* x_row = x + size_t(b_idx) * K_SIZE;
    float x0_v[16];
    float x0_sum = 0.0f;

    if (sg == 0) {
        const device T* in = logits + size_t(b_idx) * 256;
        const metal::vec<T, 4> lx0 = *(const device metal::vec<T, 4>*)(in + int(lane) * 4);
        const metal::vec<T, 4> lx1 = *(const device metal::vec<T, 4>*)(in + (32 + int(lane)) * 4);
        float v0[4];
        float v1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v0[i] = float(lx0[i]);
            v1[i] = float(lx1[i]);
        }
        float m0 = -metal::numeric_limits<float>::max();
        float m1 = -metal::numeric_limits<float>::max();
        #pragma unroll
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
        #pragma unroll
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
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p0 = float(bfloat(v0[i] * normalizer));
            const float p1 = float(bfloat(v1[i] * normalizer));
            keys[i] = (as_type<uint>(p0) | uint(int(lane) * 4 + i)) + 1u;
            keys[4 + i] = (as_type<uint>(p1) | uint((32 + int(lane)) * 4 + i)) + 1u;
        }
        float merged_probabilities[8];
        int merged_indices[8];
        const int ranks = (r_tile == 0) ? 8 : (8 - k);
        for (int rank = 0; rank < ranks; ++rank) {
            uint best = 0u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                best = keys[j] > best ? keys[j] : best;
            }
            const uint winner = simd_max(best);
            const uint w = winner - 1u;
            merged_probabilities[rank] = as_type<float>(w & 0xFFFF0000u);
            merged_indices[rank] = int(w & 0xFFFFu);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (keys[j] == winner) { keys[j] = 0u; }
            }
        }
        if (ranks == 8) {
            bfloat rounded_denominator = bfloat(0.0f);
            #pragma unroll
            for (int output = 0; output < 8; ++output) {
                rounded_denominator = bfloat(
                    float(rounded_denominator) + merged_probabilities[7 - output]);
            }
            const uint id = uint(merged_indices[7 - k]);
            if (lane == 0) {
                tg_expert[0] = id;
            }
            if (k == 0 && lane < 8) {
                const int src = 7 - int(lane);
                ids_out[b_idx * 8 + int(lane)] = uint(merged_indices[src]);
                scores_out[b_idx * 8 + int(lane)] = bfloat(
                    merged_probabilities[src] / float(rounded_denominator));
            }
        } else {
            if (lane == 0) {
                tg_expert[0] = uint(merged_indices[7 - k]);
            }
        }
    } else {
        x0_sum = moe_stock_load_vec16_b4(x_row + int(lane) * 16, x0_v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint expert = tg_expert[0];
    constexpr int ROW_W = K_SIZE / 2;
    constexpr int ROW_G = K_SIZE / GS_R;
    const size_t expert_rows = size_t(2 * I_SIZE);
    const size_t up_off = (sg & 1u) != 0u ? size_t(I_SIZE) : 0;
    const int out_row = r_tile * 8 + (int(sg) / 2) * 4;
    const size_t row_base = size_t(expert) * expert_rows + up_off + size_t(out_row);
    const device uint8_t* ws = (const device uint8_t*)w_r + row_base * ROW_W + int(lane) * 8;
    const device T* sc = s_r + row_base * ROW_G + int(lane) / (GS_R / 16);
    const device T* bs = b_r + row_base * ROW_G + int(lane) / (GS_R / 16);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (sg == 0) {
        x0_sum = moe_stock_load_vec16_b4(x_row + int(lane) * 16, x0_v);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r] += moe_qdot_4_uint2(
            *(const device uint2*)(ws + size_t(r) * ROW_W),
            x0_v, float(sc[r * ROW_G]), float(bs[r * ROW_G]), x0_sum);
    }
    for (int k_blk = 1; k_blk < K_SIZE / 512; ++k_blk) {
        float xv[16];
        const float sum = moe_stock_load_vec16_b4(
            x_row + k_blk * 512 + int(lane) * 16, xv);
        const int w_off = k_blk * 256;
        const int g_off = k_blk * (512 / GS_R);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[r] += moe_qdot_4_uint2(
                *(const device uint2*)(ws + size_t(r) * ROW_W + w_off),
                xv, float(sc[r * ROW_G + g_off]), float(bs[r * ROW_G + g_off]), sum);
        }
    }

    if ((sg & 1u) != 0u) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const T u = T(simd_sum(acc[r]));
            if (lane == 0) {
                split_up[(int(sg) / 2) * 4 + r] = u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((sg & 1u) == 0u) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const T g = T(simd_sum(acc[r]));
            const T u = split_up[(int(sg) / 2) * 4 + r];
            if (lane == 0) {
                const T s = Qwen4MoEFastSigmoid()(g);
                const T a = g * s;
                yr[size_t(slot) * I_SIZE + out_row + r] = a * u;
            }
        }
    }
    """

private let qwen4MoETailFastSource = """
    const int rows = int(idx_shape[0]);
    const uint quad = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup T routed_tg[16 * 8 * 4];
    threadgroup T shared_tg[16 * 4];
    if (rows == 1) {
        moe_tail_run<T, N_SIZE, K_SIZE, GS_S, GS_R, 1>(
            1, xs, w_s, s_s, b_s, xr, idx, w_r, s_r, b_r, scores, gate, y,
            routed_tg, shared_tg, quad, sg, lane);
    } else if (rows == 2) {
        moe_tail_run<T, N_SIZE, K_SIZE, GS_S, GS_R, 2>(
            2, xs, w_s, s_s, b_s, xr, idx, w_r, s_r, b_r, scores, gate, y,
            routed_tg, shared_tg, quad, sg, lane);
    } else if (rows == 3) {
        moe_tail_run<T, N_SIZE, K_SIZE, GS_S, GS_R, 3>(
            3, xs, w_s, s_s, b_s, xr, idx, w_r, s_r, b_r, scores, gate, y,
            routed_tg, shared_tg, quad, sg, lane);
    } else if (rows == 4) {
        moe_tail_run<T, N_SIZE, K_SIZE, GS_S, GS_R, 4>(
            4, xs, w_s, s_s, b_s, xr, idx, w_r, s_r, b_r, scores, gate, y,
            routed_tg, shared_tg, quad, sg, lane);
    } else {
        moe_tail_run<T, N_SIZE, K_SIZE, GS_S, GS_R, 8>(
            rows, xs, w_s, s_s, b_s, xr, idx, w_r, s_r, b_r, scores, gate, y,
            routed_tg, shared_tg, quad, sg, lane);
    }
    """
