// Copyright © 2026 Eigen Labs / Darkbloom.
//
// The greedy tokens of a verify window from the 6-bit target head stored in
// two bit planes: the upper four bits of every weight, and the lower two.
//
// The scan reads the upper plane of all rows and stores, per four rows and
// window position, a proven limit `p + E |x|` on the logits the full head
// would give (before and after their rounding to bf16). `E` holds the norm of
// what the lower plane can add and the rounding errors of both sums. The four
// rows with the highest limit are then scored exactly, which sets the bar. Rows
// whose limit is below the bar cannot win. The rescue launch reads the lower
// plane of all others and scores them with the packed head's own terms, order
// and rounding. The token is the first maximum of those logits, which is the
// first maximum of the full head. No draft is needed, so a wrong one costs nothing.
//
// The planes hold the checkpoint's bits, rearranged and nothing else. No
// logit is ever replaced by an estimate: a row is either scored exactly or
// proven to lose. A NaN, an infinity or a huge activation makes every row a
// survivor, so the non-finite flag is the full head's as well.
//
// On by default; `DARKBLOOM_QWEN4_PLANE_HEAD=0` turns it off, and `force`
// skips the timing at load (never the comparison).
// `DARKBLOOM_QWEN4_PLANE_HEAD_BITS=3` splits the weights 3 + 3 instead of 4 + 2:
// fewer bytes in the scan, more tiles in the rescue. The tile that sets the bar
// is then the one with the highest partial logit. The head also stays full
// where a load-time comparison of winners fails, where the timing at load does
// not favour the planes, and for a while after rounds with many survivors.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpPlaneHead: @unchecked Sendable {
    static let n = 248_320
    static let tiles = n / 4
    /// uint32 of one tile in the upper region (1,024 codes, 128 factors, 4
    /// limits, padding to 64 bytes) and in the lower region.
    static let upperStride = 1_168
    static let lowerStride = 512
    /// The same for three upper bits: 768 codes, 128 factors, 4 limits, padding.
    static let upperStride3 = 912
    static let lowerStride3 = 768
    /// Survivor tiles (of 62,020) above which a round counts as wasted. The
    /// 3-bit scan reads less, so it can afford more of them.
    static let busyTiles = bits == 3 ? 12_000 : 9_000
    /// Upper bits: 4 (default) or 3.
    static let bits: Int =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_BITS"]?
        .trimmingCharacters(in: .whitespacesAndNewlines) == "3" ? 3 : 4
    /// Tiles one SIMD group of the 3-bit rescue looks at, far apart in the
    /// vocabulary because survivors come in clusters.
    static let rescueSpan3 = 16

    private static let mode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = !["0", "false", "off", "no"].contains(mode)
    /// `DARKBLOOM_QWEN4_PLANE_HEAD_DRAFT_SEED=0` skips seeding the pruning bar
    /// with each position's draft token tile (exact either way).
    static let draftSeedEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_DRAFT_SEED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// `DARKBLOOM_QWEN4_PLANE_HEAD_BLOCK_BOUND=0` disables the per-256-block
    /// Cauchy-Schwarz bound packed into the tile's unused padding words.
    static let blockBoundEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_BLOCK_BOUND"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    private static let logRounds: Bool =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_LOG"] == "1"

    private struct Route {
        let rows: Int
        let terms: MLXFast.MLXFastKernel.Launch
        let scan: MLXFast.MLXFastKernel.Launch
        let top: MLXFast.MLXFastKernel.Launch
        let seeds: MLXFast.MLXFastKernel.Launch
        let rescue: MLXFast.MLXFastKernel.Launch
        let merge: MLXFast.MLXFastKernel.Launch
        let emptyDrafts: MLXArray

        /// `[tokens, flags, state]`, or empty when a launch is unavailable.
        func run(_ x: MLXArray, _ planes: MLXArray, drafts: MLXArray? = nil) -> [MLXArray] {
            let draftInput: MLXArray
            if Qwen4ExpPlaneHead.draftSeedEnabled, let drafts,
                drafts.shape == [rows], drafts.dtype == .int32
            {
                draftInput = drafts
            } else {
                draftInput = emptyDrafts
            }
            let prepared = terms([x])
            guard prepared.count == 2,
                case let scanned = scan([prepared[0], prepared[1], planes]),
                let limits = scanned.first, let guess = scanned.last,
                let best = top([guess]).first,
                let bar = seeds([prepared[0], best, draftInput, planes]).first,
                let state = rescue([prepared[0], limits, bar, planes]).first
            else { return [] }
            let out = merge([state])
            return out.count == 2 ? [out[0], out[1], state] : []
        }
    }

    private struct Bank {
        let sources: [MLXArray]
        let identities: [UInt]
        let stream: StreamOrDevice
        let planes: MLXArray
        let limit: Int
        let routes: [Int: Route]
    }

    private let lock = NSLock()
    private var checked: Bank?
    /// The scan state of the last call, read once it is available.
    private var last: (state: MLXArray, rows: Int)?
    private var busy = 0
    private var pause = 0

    private static func identities(_ arrays: [MLXArray]) -> [UInt]? {
        var ids: [UInt] = []
        for array in arrays {
            var id: UInt = 0
            var canCache = false
            guard _mlx_array_constant_cache_identity(&id, &canCache, array.ctx) == 0, canCache
            else { return nil }
            ids.append(id)
        }
        return ids
    }

    /// Current constant-cache identities for `linear`, for adoption checks.
    func headIdentities(_ linear: Linear?) -> [UInt]? {
        guard let head = linear as? QuantizedLinear, let biases = head.biases else { return nil }
        return Self.identities([head.weight, head.scales, biases])
    }

    /// True when the 8-row paired PlaneHead route was verified and qualified.
    func supportsPairedWidth8(_ linear: Linear?, limit: Int) -> Bool {
        guard Qwen4ExpCopyPrefix.pairHeadEnabled,
            let ids = headIdentities(linear),
            let bank = lock.withLock({ checked }), bank.limit == limit,
            bank.routes[8] != nil, bank.stream == .default,
            ids == bank.identities
        else { return false }
        return true
    }

    /// Greedy tokens and non-finite flags (`[W]` int32 each) of a verify
    /// window `x [1, W, 2048]`: the values of `CBv2ParallelArgMax.pick` on the full head's logits below
    /// `limit`. nil where the full head must run.
    func pick(_ linear: Linear?, x: MLXArray, limit: Int, drafts: MLXArray? = nil)
        -> (tokens: MLXArray, nonFinite: MLXArray)?
    {
        guard let head = linear as? QuantizedLinear, let biases = head.biases,
            x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048, x.dtype == .bfloat16,
            let bank = lock.withLock({ checked }), bank.limit == limit,
            let route = bank.routes[x.dim(1)], bank.stream == .default,
            Self.identities([head.weight, head.scales, biases]) == bank.identities,
            admitted()
        else { return nil }
        let out = route.run(x, bank.planes, drafts: drafts)
        guard out.count == 3 else { return nil }
        lock.withLock { last = (out[2], x.dim(1)) }
        return (out[0], out[1])
    }

    /// Looks at the last round's survivor count without waiting for it. Three
    /// busy rounds in a row give the next 32 rounds to the full head. This
    /// only chooses between two exact routes.
    private func admitted() -> Bool {
        lock.withLock {
            if let (state, rows) = last {
                var ready = false
                if _mlx_array_is_available(&ready, state.ctx) == 0, ready {
                    last = nil
                    let count = Int(state.asArray(UInt32.self)[5 * rows])
                    let threshold = rows > 4 ? Self.busyTiles * 2 : Self.busyTiles
                    busy = count > threshold ? busy + 1 : 0
                    if Self.logRounds {
                        FileHandle.standardError.write(
                            Data("[qwen4-plane-head] rows=\(rows) survivor tiles=\(count)\n".utf8))
                    }
                    if busy >= 3 {
                        busy = 0
                        pause = 32
                    }
                }
            }
            guard pause > 0 else { return true }
            pause -= 1
            return false
        }
    }

    /// Builds the planes and publishes the widths whose winners and flags
    /// equal the full head's on every probe and that were faster at load.
    func prepare(_ linear: Linear, limit: Int, full: @escaping (MLXArray) -> MLXArray) {
        lock.withLock { checked = nil }
        guard Self.enabled, Device.defaultDevice().deviceType == .gpu,
            let head = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: head)) == ObjectIdentifier(QuantizedLinear.self),
            head.mode == .affine, head.bits == 6, head.groupSize == 64,
            head.bias == nil, head.globalScale == nil, let biases = head.biases,
            head.weight.dtype == .uint32, head.weight.shape == [Self.n, 384],
            head.scales.dtype == .bfloat16, head.scales.shape == [Self.n, 32],
            biases.dtype == .bfloat16, biases.shape == head.scales.shape,
            limit > 4, limit <= Self.n
        else { return }
        let sources = [head.weight, head.scales, biases].map { array -> MLXArray in
            var copy = mlx_array_new()
            mlx_array_set(&copy, array.ctx)
            return MLXArray(copy)
        }
        guard let ids = Self.identities(sources) else { return }
        let bank: Bank? = try? withError { error -> Bank? in
            let split = Self.bits == 3
            guard let planes = (split ? Self.pack3 : Self.pack)(
                sources, grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
                outputShapes: [[
                    Self.tiles * (split
                        ? Self.upperStride3 + Self.lowerStride3
                        : Self.upperStride + Self.lowerStride)
                ]],
                outputDTypes: [.uint32]
            ).first else { return nil }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(planes)

            var routes: [Int: Route] = [:]
            for rows in 2 ... 4 {
                let route = split
                    ? Self.route3(rows: rows, limit: limit) : Self.route(rows: rows, limit: limit)
                try error.check()
                let probes = Self.probes(rows: rows, limit: limit, sources: sources)
                var same = true
                for (probeIdx, x) in probes.enumerated() {
                    let seedDrafts: MLXArray? =
                        Self.draftSeedEnabled && probeIdx % 2 == 0
                        ? MLXArray((0 ..< rows).map { Int32((probeIdx * 7_919 + $0 * 60_013 + 11) % limit) })
                        : nil
                    let out = route.run(x, planes, drafts: seedDrafts)
                    guard out.count == 3,
                        let reference = CBv2ParallelArgMax.pick(
                            full(x).reshaped([rows, Self.n]), validVocab: limit)
                    else {
                        same = false
                        break
                    }
                    // A flagged position commits nothing, so its token is not read.
                    let flags = all(out[1] .== reference.nonFinite)
                    let tokens = all((out[0] .== reference.tokens) .|| (reference.nonFinite .!= 0))
                    try error.check()
                    try checkedEval(flags, tokens)
                    guard flags.item(Bool.self), tokens.item(Bool.self) else {
                        same = false
                        break
                    }
                }
                guard same else { continue }
                // The first three probes have a clear winner, as accepted text does.
                let faster = try Self.mode == "force" || Qwen4ExpKernelChoice.preferAlternative(
                    split ? "plane head 3 bits rows=\(rows)" : "plane head rows=\(rows)", outputs: 2
                ) { alternative, i in
                    let x = probes[i]
                    if alternative { return Array(route.run(x, planes).prefix(2)) }
                    guard let picked = CBv2ParallelArgMax.pick(
                        full(x).reshaped([rows, Self.n]), validVocab: limit)
                    else { return [] }
                    return [picked.tokens, picked.nonFinite]
                }
                try error.check()
                if faster { routes[rows] = route }
            }
            // Shared 8-row paired PlaneHead scan (`DARKBLOOM_QWEN4_MTP_PAIR_HEAD`):
            // verified bit-for-bit against the full head on all 8-row probes (with
            // and without draft seeds), then raced directly against two 4-row
            // PlaneHead scans via 24 balanced pairs.
            if Qwen4ExpCopyPrefix.pairHeadEnabled, let route4 = routes[4] {
                let route8 = split
                    ? Self.route3(rows: 8, limit: limit) : Self.route(rows: 8, limit: limit)
                try error.check()
                let probes8 = Self.probes(rows: 8, limit: limit, sources: sources)
                var same8 = true
                for (probeIdx, x) in probes8.enumerated() {
                    let seedDrafts: MLXArray? =
                        Self.draftSeedEnabled && probeIdx % 2 == 0
                        ? MLXArray((0 ..< 8).map { Int32((probeIdx * 7_919 + $0 * 60_013 + 11) % limit) })
                        : nil
                    let out = route8.run(x, planes, drafts: seedDrafts)
                    // Compare against two 4-row full-head calls (the exact
                    // incumbent `route8` replaces; 8-row `quantizedMM` can
                    // switch from `qmv` to tiled `qmm` with different rounding).
                    let refLogits = concatenated(
                        [
                            full(contiguous(x[0..., 0 ..< 4, 0...])),
                            full(contiguous(x[0..., 4 ..< 8, 0...])),
                        ], axis: 1)
                    guard out.count == 3,
                        let reference = CBv2ParallelArgMax.pick(
                            refLogits.reshaped([8, Self.n]), validVocab: limit)
                    else {
                        same8 = false
                        break
                    }
                    let flags = all(out[1] .== reference.nonFinite)
                    let tokens = all((out[0] .== reference.tokens) .|| (reference.nonFinite .!= 0))
                    try error.check()
                    try checkedEval(flags, tokens)
                    guard flags.item(Bool.self), tokens.item(Bool.self) else {
                        same8 = false
                        break
                    }
                }
                if same8 {
                    let pairs4: [(MLXArray, MLXArray, MLXArray, MLXArray, MLXArray)] = (0 ..< 3).map { i in
                        let x = probes8[i]
                        let winners = (0 ..< 8).map { Int32((i * 7_919 + $0 * 60_013 + 11) % limit) }
                        return (
                            contiguous(x[0..., 0 ..< 4, 0...]),
                            contiguous(x[0..., 4 ..< 8, 0...]),
                            MLXArray(winners),
                            MLXArray(Array(winners[0 ..< 4])),
                            MLXArray(Array(winners[4 ..< 8]))
                        )
                    }
                    eval(pairs4.flatMap { [$0.0, $0.1, $0.2, $0.3, $0.4] })
                    let faster8 = try Self.mode == "force" || Qwen4ExpKernelChoice.preferAlternative(
                        split ? "plane head 3 bits pair rows=8" : "plane head pair rows=8",
                        outputs: 2, trials: 24, cutoff: 0.99
                    ) { alternative, i in
                        let slot = i % 3
                        if alternative {
                            return Array(
                                route8.run(probes8[slot], planes, drafts: pairs4[slot].2).prefix(2))
                        }
                        let a = route4.run(pairs4[slot].0, planes, drafts: pairs4[slot].3)
                        let b = route4.run(pairs4[slot].1, planes, drafts: pairs4[slot].4)
                        guard a.count == 3, b.count == 3 else { return [] }
                        return [
                            concatenated([a[0], b[0]], axis: 0),
                            concatenated([a[1], b[1]], axis: 0),
                        ]
                    }
                    try error.check()
                    if faster8 { routes[8] = route8 }
                }
            }
            guard !routes.isEmpty else { return nil }
            return Bank(
                sources: sources, identities: ids, stream: .default,
                planes: planes, limit: limit, routes: routes)
        }
        lock.withLock {
            checked = bank
            last = nil
            busy = 0
            pause = 0
        }
        FileHandle.standardError.write(
            Data("[qwen4-plane-head] \(Self.bits == 3 ? "3 upper bits, " : "")selected widths \(bank?.routes.keys.sorted() ?? [])\n".utf8))
    }

    private static func route(rows: Int, limit: Int) -> Route {
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("TILES", tiles),
        ]
        let emptyDrafts = MLXArray([Int32](repeating: -1, count: rows))
        eval(emptyDrafts)
        return Route(
            rows: rows,
            terms: termsKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8, 288], [rows, 9]], outputDTypes: [.float32, .float32]),
            scan: scanKernel.prepare(
                template: shape + [("BLOCK_BOUND", blockBoundEnabled)],
                grid: rows == 8 ? (32, 2, (limit + 3) / 4) : (32, 2, (limit + 7) / 8),
                threadGroup: (32, 2, 1),
                outputShapes: [[rows == 8 ? (limit + 3) / 4 : (limit + 7) / 8 * 2, rows]],
                outputDTypes: [.uint16]),
            top: topKernel.prepare(
                template: shape, grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32], initValue: 0),
            seeds: seedKernel.prepare(
                template: shape, grid: (32, 1, rows), threadGroup: (32, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32]),
            rescue: rescueKernel.prepare(
                template: shape, grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
                outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
            merge: mergeKernel.prepare(
                template: [("TC", rows)],
                grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]),
            emptyDrafts: emptyDrafts)
    }

    private static func route3(rows: Int, limit: Int) -> Route {
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("TILES", tiles),
        ]
        let groups = ((limit + 3) / 4 + rescueSpan3 - 1) / rescueSpan3
        let emptyDrafts = MLXArray([Int32](repeating: -1, count: rows))
        eval(emptyDrafts)
        return Route(
            rows: rows,
            terms: termsKernel3.prepare(
                template: [("T", DType.bfloat16), ("TC", rows)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2, rows, 8, 288], [rows, 9]], outputDTypes: [.float32, .float32]),
            scan: scanKernel3.prepare(
                template: shape + [("BLOCK_BOUND", blockBoundEnabled)],
                grid: rows == 8 ? (32, 2, (limit + 3) / 4) : (32, 2, (limit + 7) / 8),
                threadGroup: (32, 2, 1),
                outputShapes: [
                    [rows == 8 ? (limit + 3) / 4 : (limit + 7) / 8 * 2, rows],
                    [rows == 8 ? (limit + 3) / 4 : (limit + 7) / 8 * 2, rows],
                ],
                outputDTypes: [.uint16, .uint16]),
            top: topKernel.prepare(
                template: shape, grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32], initValue: 0),
            seeds: seedKernel3.prepare(
                template: shape, grid: (32, 1, rows), threadGroup: (32, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32]),
            rescue: rescueKernel3.prepare(
                template: shape + [("SPAN", rescueSpan3), ("GROUPS", groups)],
                grid: (32, 1, groups), threadGroup: (32, 1, 1),
                outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
            merge: mergeKernel.prepare(
                template: [("TC", rows)],
                grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]),
            emptyDrafts: emptyDrafts)
    }

    /// Synthetic windows: clear winners, near ties between two real rows,
    /// noise that certifies nothing, all-equal logits and non-finite input.
    private static func probes(rows: Int, limit: Int, sources: [MLXArray])
        -> [MLXArray]
    {
        func unit(_ v: MLXArray) -> MLXArray {
            v / sqrt(sum(v * v, axis: -1, keepDims: true))
        }
        func vectors(_ ids: [Int]) -> MLXArray {
            let at = MLXArray(ids.map { Int32($0) })
            return unit(
                dequantized(
                    sources[0][at], scales: sources[1][at], biases: sources[2][at],
                    groupSize: 64, bits: 6
                ).asType(.float32))
        }
        func noise(_ key: Int) -> MLXArray {
            unit(MLXRandom.normal([rows, 2048], key: MLXRandom.key(UInt64(0x504C_4100 + key))))
        }
        func window(_ v: MLXArray) -> MLXArray {
            v.asType(.bfloat16).reshaped([1, rows, 2048])
        }
        var out: [MLXArray] = []
        func add(_ x: MLXArray) { out.append(window(x)) }
        for i in 0 ..< 48 {
            let a = (0 ..< rows).map { (i * 7_919 + $0 * 60_013 + 11) % limit }
            // The timed probes should leave about as many tiles as real text.
            let cosine =
                bits == 3 && i < 3
                ? [Float(0.5), 0.48, 0.46][i] : [Float(0.5), 0.4, 0.3, 0.2][i < 3 ? i : i % 4]
            let scale = [Float(60), 100, 20, 300][i % 4]
            add((vectors(a) * cosine + noise(i) * (1 - cosine * cosine).squareRoot()) * scale)
        }
        for i in 0 ..< 48 {
            // Near ties, half of them between neighbours in one tile.
            let a = (0 ..< rows).map { (i * 5_003 + $0 * 41_011 + 3) % (limit - 8) }
            let b = a.map { i % 2 == 0 ? $0 + 1 : ($0 * 31 + 17) % limit }
            add((vectors(a) + vectors(b) + noise(1_000 + i) * 0.05) * 50)
        }
        for i in 0 ..< 4 { add(noise(2_000 + i) * 80) }
        add(MLXArray.zeros([rows, 2048]))
        for bad in [Float.nan, .infinity, 1e30] {
            var values = [Float](repeating: 0.25, count: 2048 * rows)
            values[700] = bad
            add(MLXArray(values, [rows, 2048]))
        }
        return out
    }

    private static let pack = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packSource, ensureRowContiguous: true)
    private static let termsKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms",
        inputNames: ["x"], outputNames: ["terms", "norms"],
        source: termsSource, header: header, ensureRowContiguous: true)
    private static let scanKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan",
        inputNames: ["terms", "norms", "bank"], outputNames: ["limits"],
        source: scanSource, header: header, ensureRowContiguous: true)
    private static let topKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_top",
        inputNames: ["limits"], outputNames: ["best"],
        source: topSource, header: header, ensureRowContiguous: true, atomicOutputs: true)
    private static let seedKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_seed",
        inputNames: ["terms", "best", "drafts", "bank"], outputNames: ["seeds"],
        source: seedSource, header: header, ensureRowContiguous: true)
    private static let rescueKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_rescue",
        inputNames: ["terms", "limits", "seeds", "bank"], outputNames: ["state"],
        source: rescueSource, header: header, ensureRowContiguous: true, atomicOutputs: true)
    private static let mergeKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_merge",
        inputNames: ["state"], outputNames: ["tokens", "flags"],
        source: mergeSource, ensureRowContiguous: true)

    // Upper region, per tile: eight blocks of 32 uint4 (one uint per row:
    // weights 0...3 in the low nibbles, 4...7 in the high ones), 128 bf16 pairs
    // (scale, bias) and one float4 of limits. Lower region: eight blocks of 32
    // ushort4, two bits a weight.
    static let packSource = """
        constexpr uint TILES = 62080;
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        threadgroup float4 parts[8];
        threadgroup float4 sizes[8];
        device uint* upper = bank + tile * 1168;
        device uint* lower = bank + TILES * 1168 + tile * 512;
        const device ushort* src = (const device ushort*)w
            + tile * 4 * 768 + block * 96 + lane * 3;
        uint4 high = uint4(0);
        ushort4 low = ushort4(0);
        float4 rest = float4(0.0f);
        float4 size = float4(0.0f);
        for (uint r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768;
          const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
          const uint index = (tile * 4 + r) * 32 + block * 4 + lane / 8;
          const float s = metal::abs(float(scales[index]));
          const float b = metal::abs(float(biases[index]));
          for (uint i = 0; i < 8; ++i) {
            const uint q = uint(bits >> (6 * i)) & 63u;
            high[r] |= (q >> 2) << (8 * (i % 4) + 4 * (i / 4));
            low[r] |= ushort((q & 3u) << (2 * i));
            // 1/64 of 1.5 covers the rounding of the lane sum in bf16.
            const float d = s * (metal::abs(float(q & 3u) - 1.5f) + 0.0234375f);
            rest[r] += d * d;
            const float a = 63.0f * s + b;
            size[r] += a * a;
          }
        }
        ((device uint4*)(upper + block * 128))[lane] = high;
        ((device ushort4*)(lower + block * 64))[lane] = low;
        if (lane < 16) {
          const uint index = (tile * 4 + lane % 4) * 32 + block * 4 + lane / 4;
          upper[1024 + block * 16 + lane] = as_type<uint>(ushort2(
              as_type<ushort>(scales[index]), as_type<ushort>(biases[index])));
        }
        if (lane < 12 && block == 0) upper[1156 + lane] = 0;
        rest = simd_sum(rest);
        size = simd_sum(size);
        if (lane == 0) {
          parts[block] = rest;
          sizes[block] = size;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          for (uint k = 1; k < 8; ++k) {
            rest += parts[k];
            size += sizes[k];
          }
          // 2^-15 of the term sizes is over four times the rounding error of
          // both fp32 sums; the last factor covers this arithmetic itself.
          const float4 limit =
              (metal::sqrt(rest) + metal::sqrt(size) * 0x1p-15f) * (1.0f + 0x1p-10f);
          *(device float4*)(upper + 1152) = limit;
          // Pack per-256-block Cauchy-Schwarz ratios into unused padding words
          // `upper[1156..1163]` (32 bytes = 4 rows x 8 blocks, rounded up).
          for (uint r = 0; r < 4; ++r) {
            const float er = limit[r];
            uchar4 q03 = uchar4(0), q47 = uchar4(0);
            if (!metal::isfinite(er)) {
              q03 = uchar4(255);
              q47 = uchar4(255);
            } else if (er > 0.0f) {
              for (uint k = 0; k < 8; ++k) {
                const float erk =
                    (metal::sqrt(parts[k][r]) + metal::sqrt(sizes[k][r]) * 0x1p-15f)
                    * (1.0f + 0x1p-10f);
                uint q = 0u;
                if (erk > 0.0f) {
                  const float ratio = metal::clamp((erk / er) * (1.0f + 0x1p-12f), 0.0f, 1.0f);
                  q = metal::min(255u, metal::max(1u, uint(metal::ceil(ratio * 255.0f))));
                }
                if (k < 4) q03[k] = uchar(q); else q47[k - 4] = uchar(q);
              }
            }
            upper[1156 + r * 2] = as_type<uint>(q03);
            upper[1156 + r * 2 + 1] = as_type<uint>(q47);
          }
        }
        """

    // `plane_lane_sum` and `plane_dot` are the packed head's `load_head_input`
    // sum and `head_dot` (MLX, Copyright © 2023 Apple Inc., MIT).
    static let header = """
        using namespace metal;

        template <typename T>
        inline float plane_lane_sum(const device T* x) {
            float sum = 0.0f;
            for (int i = 0; i < 8; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
            }
            return sum;
        }

        inline void plane_scale(thread float* xt) {
            for (int i = 0; i < 8; i += 4) {
                xt[i + 1] = xt[i + 1] / 64.0f;
                xt[i + 2] = xt[i + 2] / 16.0f;
                xt[i + 3] = xt[i + 3] / 4.0f;
            }
        }

        // The twelve fragments of eight 6-bit weights, from the two planes.
        inline void plane_fragments(uint high, ushort low, thread float* wf) {
            for (int i = 0; i < 2; ++i) {
                uint q[4];
                for (int j = 0; j < 4; ++j) {
                    q[j] = (((high >> (8 * j + 4 * i)) & 15u) << 2)
                        | ((uint(low) >> (2 * j + 8 * i)) & 3u);
                }
                thread float* w6 = wf + 6 * i;
                w6[0] = q[0];
                w6[1] = (q[1] & 3u) << 6;
                w6[2] = q[1] >> 2;
                w6[3] = (q[2] & 15u) << 4;
                w6[4] = q[2] >> 4;
                w6[5] = q[3] << 2;
            }
        }

        inline float plane_dot(const thread float* wf, const thread float* xt,
                               float scale, float bias, float sum) {
            float accum = 0.0f;
            for (int i = 0; i < 2; ++i) {
                const thread float* x4 = xt + 4 * i;
                const thread float* w6 = wf + 6 * i;
                accum += w6[0] * x4[0];
                accum += w6[1] * x4[1];
                accum += w6[2] * (x4[1] * 256.0f);
                accum += w6[3] * x4[2];
                accum += w6[4] * (x4[2] * 256.0f);
                accum += w6[5] * x4[3];
            }
            return scale * accum + sum * bias;
        }

        // The packed head's partial sums of one lane for the four rows of a
        // tile and the window positions in `open`.
        template <typename T, int TC, int TILES>
        inline void plane_exact(const device uint* bank, const device float* terms, uint tile,
                                uint open, uint lane, thread float (&result)[TC][4]) {
            const device uint* upper = bank + tile * 1168;
            const device uint* lower = bank + uint(TILES) * 1168 + tile * 512;
            const device uint4* factors = (const device uint4*)(upper + 1024);
            for (uint k = 0; k < 8; ++k) {
                const uint4 codes = ((const device uint4*)(upper + k * 128))[lane];
                const ushort4 rest = ((const device ushort4*)(lower + k * 64))[lane];
                const uint4 f = factors[k * 4 + lane / 8];
                float wf[4][12];
                for (int r = 0; r < 4; ++r) plane_fragments(codes[r], rest[r], wf[r]);
                for (int t = 0; t < TC; ++t) {
                    if ((open & (1u << t)) == 0) continue;
                    const device float* p = terms + (uint(t) * 8 + k) * 288;
                    float xt[8];
                    for (uint i = 0; i < 8; ++i) xt[i] = p[8 * lane + i];
                    plane_scale(xt);
                    const float sum = p[256 + lane];
                    for (int r = 0; r < 4; ++r) {
                        const ushort2 pair = as_type<ushort2>(f[r]);
                        result[t][r] += plane_dot(wf[r], xt, float(as_type<T>(pair.x)),
                                                  float(as_type<T>(pair.y)), sum);
                    }
                }
            }
        }

        // Order of bf16 values as integers; -0 equals +0, NaN is above all.
        inline uint plane_key(bfloat v) {
            ushort u = as_type<ushort>(v);
            if ((u & 0x7fff) > 0x7f80) return 0xffffu;
            if ((u & 0x7fff) == 0) u = 0;
            return (u & 0x8000) ? uint(ushort(~u)) : uint(u) | 0x8000u;
        }
        inline bool plane_finite(bfloat v) {
            return (as_type<ushort>(v) & 0x7f80) != 0x7f80;
        }
        """

    static let termsSource = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        threadgroup float parts[8];
        const device T* v = x + (t * 8 + block) * 256 + lane * 8;
        device float* p = terms + (t * 8 + block) * 288;
        const float4 a = float4(v[0], v[1], v[2], v[3]);
        const float4 b = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2 * lane] = a;
        ((device float4*)p)[2 * lane + 1] = b;
        p[256 + lane] = plane_lane_sum(v);
        const float part = simd_sum(dot(a, a) + dot(b, b));
        if (lane == 0) parts[block] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          float total = part;
          for (uint k = 1; k < 8; ++k) total += parts[k];
          const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
          // Huge, infinite or NaN: no row may be dropped. Tiny: squares may
          // have been flushed, so keep a floor far below any useful norm.
          const float gnorm = norm < 1.0e15f ? metal::max(norm, 1.0e-15f) : INFINITY;
          norms[t * 9] = gnorm;
          const float inv255 = (1.0f / 255.0f) * (1.0f + 0x1p-12f);
          for (uint k = 0; k < 8; ++k) {
            if (!metal::isfinite(gnorm)) {
              norms[t * 9 + 1 + k] = INFINITY;
            } else {
              const float bk = metal::sqrt(parts[k]) * (1.0f + 0x1p-10f);
              const float safe_bk = bk < 1.0e15f ? metal::max(bk, 1.0e-15f) : INFINITY;
              norms[t * 9 + 1 + k] = safe_bk * inv255;
            }
          }
        }
        """

    /// The best exact logit of the four rows with the highest limit, plus the
    /// draft token's tile when supplied (always sound: any finite exact logit
    /// is at most the true maximum).
    static let seedSource = """
        const uint t = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const uint tile = 65535u - (best[t] & 65535u);
        const device float* row_terms = terms + uint(t) * 8u * 288u;
        uint key = 0;
        if (tile * 4 < uint(LIMIT)) {
          float result[1][4] = {};
          plane_exact<T, 1, TILES>(bank, row_terms, tile, 1u, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int r = 0; r < ids; ++r) {
            const T value = T(simd_sum(result[0][r]));
            if (plane_finite(value)) key = metal::max(key, plane_key(value));
          }
        }
        const int draft_id = drafts[t];
        if (draft_id >= 0 && uint(draft_id) < uint(LIMIT)) {
          const uint draft_tile = uint(draft_id) >> 2;
          if (draft_tile != tile) {
            float result[1][4] = {};
            plane_exact<T, 1, TILES>(bank, row_terms, draft_tile, 1u, lane, result);
            const int ids = metal::min(4, LIMIT - int(draft_tile) * 4);
            for (int r = 0; r < ids; ++r) {
              const T value = T(simd_sum(result[0][r]));
              if (plane_finite(value)) key = metal::max(key, plane_key(value));
            }
          }
        }
        if (lane == 0) seeds[t] = key;
        """

    // limits: the highest limit of each tile, as an ordered bf16 key.
    // For TC == 8, both SIMD groups of a threadgroup share the same tile
    // (sg=0 handles rows 0..3, sg=1 handles rows 4..7): identical register
    // footprint and occupancy as TC == 4, while reading the 290 MB upper plane
    // once from DRAM via the shared core L1 cache!
    static let scanSource = """
        constexpr int HALF = (TC == 8) ? 4 : TC;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tile = (TC == 8)
            ? threadgroup_position_in_grid.z
            : (threadgroup_position_in_grid.z * 2 + sg);
        const int base = (TC == 8) ? int(sg) * 4 : 0;
        const uint lane = thread_index_in_simdgroup;
        const device uint* upper = bank + tile * 1168;
        const device uint4* factors = (const device uint4*)(upper + 1024);
        float4 partial[HALF];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < HALF; ++j) partial[j] = float4(0.0f);
        for (uint k = 0; k < 8; ++k) {
          const uint4 codes = ((const device uint4*)(upper + k * 128))[lane];
          const uint4 f = factors[k * 4 + lane / 8];
          float4 a[HALF], b[HALF];
          float sums[HALF];
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < HALF; ++j) {
            const device float* p = terms + (uint(base + j) * 8 + k) * 288;
            a[j] = ((const device float4*)p)[2 * lane];
            b[j] = ((const device float4*)p)[2 * lane + 1];
            sums[j] = p[256 + lane];
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            const uchar4 c = as_type<uchar4>(codes[r]);
            const float4 lo = float4(c & uchar4(15));
            const float4 hi = float4(c >> uchar4(4));
            const ushort2 pair = as_type<ushort2>(f[r]);
            const float s = float(as_type<T>(pair.x));
            const float s4 = 4.0f * s;
            const float mid = float(as_type<T>(pair.y)) + 1.5f * s;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < HALF; ++j) {
              partial[j][r] += s4 * (dot(lo, a[j]) + dot(hi, b[j])) + mid * sums[j];
            }
          }
        }
        const float4 reach = *(const device float4*)(upper + 1152);
        const int ids = metal::min(4, LIMIT - int(tile) * 4);
        uint2 qwords[4];
        if (BLOCK_BOUND && lane == 0) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            qwords[r] = uint2(upper[1156 + r * 2], upper[1156 + r * 2 + 1]);
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < HALF; ++j) {
          const int t = base + j;
          const float4 sums = simd_sum(partial[j]);
          if (lane != 0) continue;
          const float gnorm = norms[t * 9];
          float4 eff = float4(gnorm);
          if (BLOCK_BOUND && metal::isfinite(gnorm)) {
            const float4 bn03 = float4(
                norms[t * 9 + 1], norms[t * 9 + 2], norms[t * 9 + 3], norms[t * 9 + 4]);
            const float4 bn47 = float4(
                norms[t * 9 + 5], norms[t * 9 + 6], norms[t * 9 + 7], norms[t * 9 + 8]);
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 4; ++r) {
              const float b = dot(float4(as_type<uchar4>(qwords[r].x)), bn03)
                  + dot(float4(as_type<uchar4>(qwords[r].y)), bn47);
              eff[r] = metal::min(gnorm, b);
            }
          }
          const float4 top = sums + reach * eff;
          uint most = 0;
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            if (r < ids) most = metal::max(most, plane_key(bfloat(top[r])));
          }
          limits[tile * TC + t] = ushort(most);
        }
        """

    /// The tile with the highest limit, the lowest one on a tie.
    static let topSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint tile = threadgroup_position_in_grid.z * 32 + lane;
        for (int t = 0; t < TC; ++t) {
          const uint word = simd_max(tile * 4 < uint(LIMIT)
              ? (uint(limits[tile * TC + t]) << 16) | (65535u - tile) : 0u);
          if (lane == 0) atomic_fetch_max_explicit(&best[t], word, memory_order_relaxed);
        }
        """

    // state: [TC][4] best (key << 16 | inverted low id) per 65,536 ids, [TC]
    // non-finite flags, [1] tiles scored exactly.
    static let rescueSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z * 32;
        uint wanted = 0;
        if ((first + lane) * 4 < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[(first + lane) * TC + t]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0 ? 1u << lane : 0u);
        if (hits == 0) return;
        if (lane == 0) {
          atomic_fetch_add_explicit(&state[TC * 5], popcount(hits), memory_order_relaxed);
        }
        while (hits != 0) {
          const uint at = ctz(hits);
          hits &= hits - 1;
          const uint tile = first + at;
          const uint open = simd_shuffle(wanted, ushort(at));
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          constexpr int HALF = (TC == 8) ? 4 : TC;
          constexpr int HALVES = (TC == 8) ? 2 : 1;
          for (int h = 0; h < HALVES; ++h) {
            const int base = h * 4;
            const uint subOpen = (TC == 8) ? ((open >> base) & 0xFu) : open;
            if (subOpen == 0) continue;
            float result[HALF][4] = {};
            plane_exact<T, HALF, TILES>(
                bank, terms + uint(base) * 8u * 288u, tile, subOpen, lane, result);
            for (int j = 0; j < HALF; ++j) {
              if ((subOpen & (1u << j)) == 0) continue;
              const int t = base + j;
              for (int r = 0; r < ids; ++r) {
                const T value = T(simd_sum(result[j][r]));
                if (lane != 0) continue;
                if (!plane_finite(value)) {
                  atomic_store_explicit(&state[TC * 4 + t], 1u, memory_order_relaxed);
                  continue;
                }
                const uint id = tile * 4 + uint(r);
                const uint key = plane_key(value);
                if (key < seeds[t]) continue;
                atomic_fetch_max_explicit(&state[t * 4 + id / 65536u],
                    (key << 16) | (65535u - id % 65536u), memory_order_relaxed);
              }
            }
          }
        }
        """

    static let mergeSource = """
        const uint t = thread_position_in_grid.x;
        uint best = 0, id = 0;
        for (uint s = 0; s < 4; ++s) {
          const uint word = state[t * 4 + s];
          if ((word >> 16) > best) {
            best = word >> 16;
            id = s * 65536u + (65535u - (word & 65535u));
          }
        }
        tokens[t] = int(id);
        flags[t] = int(state[TC * 4 + t]);
        """

    // MARK: Three upper bits. `top` and `merge` are shared.

    private static let pack3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack3",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packSource3, header: header3, ensureRowContiguous: true)
    private static let termsKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms3",
        inputNames: ["x"], outputNames: ["terms", "norms"],
        source: termsSource3, header: header3, ensureRowContiguous: true)
    private static let scanKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan3",
        inputNames: ["terms", "norms", "bank"], outputNames: ["limits", "guess"],
        source: scanSource3, header: header3, ensureRowContiguous: true)
    private static let seedKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_seed3",
        inputNames: ["terms", "best", "drafts", "bank"], outputNames: ["seeds"],
        source: seedSource3, header: header3, ensureRowContiguous: true)
    private static let rescueKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_rescue3",
        inputNames: ["terms", "limits", "seeds", "bank"], outputNames: ["state"],
        source: rescueSource3, header: header3, ensureRowContiguous: true, atomicOutputs: true)
    private static let header3 = header + "\n" + splitHeader

    static let splitHeader = """
        inline uint4 plane_unpack3(const device uint* p) {
            const uint3 w = uint3(p[0], p[1], p[2]);
            return uint4(w, (w.x >> 24) | ((w.y >> 24) << 8) | ((w.z >> 24) << 16));
        }

        // `plane_fragments` for three upper and three lower bits.
        inline void plane_fragments3(uint high, uint low, thread float* wf) {
            for (int i = 0; i < 2; ++i) {
                uint q[4];
                for (int j = 0; j < 4; ++j) {
                    const int at = 3 * (j + 4 * i);
                    q[j] = (((high >> at) & 7u) << 3) | ((low >> at) & 7u);
                }
                thread float* w6 = wf + 6 * i;
                w6[0] = q[0];
                w6[1] = (q[1] & 3u) << 6;
                w6[2] = q[1] >> 2;
                w6[3] = (q[2] & 15u) << 4;
                w6[4] = q[2] >> 4;
                w6[5] = q[3] << 2;
            }
        }

        template <typename T, int TC, int TILES>
        inline void plane_exact3(const device uint* bank, const device float* terms, uint tile,
                                uint open, uint lane, thread float (&result)[TC][4]) {
            const device uint* upper = bank + tile * 912;
            const device uint* lower = bank + uint(TILES) * 912 + tile * 768;
            const device uint4* factors = (const device uint4*)(upper + 768);
            for (uint k = 0; k < 8; ++k) {
                const uint4 codes = plane_unpack3(upper + k * 96 + lane * 3);
                const uint4 rest = plane_unpack3(lower + k * 96 + lane * 3);
                const uint4 f = factors[k * 4 + lane / 8];
                float wf[4][12];
                for (int r = 0; r < 4; ++r) plane_fragments3(codes[r], rest[r], wf[r]);
                for (int t = 0; t < TC; ++t) {
                    if ((open & (1u << t)) == 0) continue;
                    const device float* p = terms + (uint(t) * 8 + k) * 288;
                    float xt[8];
                    for (uint i = 0; i < 8; ++i) xt[i] = p[8 * lane + i];
                    plane_scale(xt);
                    const float sum = p[256 + lane];
                    for (int r = 0; r < 4; ++r) {
                        const ushort2 pair = as_type<ushort2>(f[r]);
                        result[t][r] += plane_dot(wf[r], xt, float(as_type<T>(pair.x)),
                                                  float(as_type<T>(pair.y)), sum);
                    }
                }
            }
        }
        """

    // Upper and lower region alike: eight blocks of 32 x 3 uints, 24 bits a row.
    static let packSource3 = """
        constexpr uint TILES = 62080;
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        threadgroup float4 parts[8];
        threadgroup float4 sizes[8];
        device uint* upper = bank + tile * 912;
        device uint* lower = bank + TILES * 912 + tile * 768;
        const device ushort* src = (const device ushort*)w
            + tile * 4 * 768 + block * 96 + lane * 3;
        uint4 high = uint4(0), low = uint4(0);
        float4 rest = float4(0.0f);
        float4 size = float4(0.0f);
        for (uint r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768;
          const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
          const uint index = (tile * 4 + r) * 32 + block * 4 + lane / 8;
          const float s = metal::abs(float(scales[index]));
          const float b = metal::abs(float(biases[index]));
          for (uint i = 0; i < 8; ++i) {
            const uint q = uint(bits >> (6 * i)) & 63u;
            high[r] |= (q >> 3) << (3 * i);
            low[r] |= (q & 7u) << (3 * i);
            // 1/64 of 3.5 covers the rounding of the lane sum in bf16.
            const float d = s * (metal::abs(float(q & 7u) - 3.5f) + 0.0546875f);
            rest[r] += d * d;
            const float a = 63.0f * s + b;
            size[r] += a * a;
          }
        }
        // Rows 0...2 in the low 24 bits of three uints, row 3 in their top bytes.
        for (uint i = 0; i < 3; ++i) {
          upper[block * 96 + lane * 3 + i] = high[i] | (((high.w >> (8 * i)) & 255u) << 24);
          lower[block * 96 + lane * 3 + i] = low[i] | (((low.w >> (8 * i)) & 255u) << 24);
        }
        if (lane < 16) {
          const uint index = (tile * 4 + lane % 4) * 32 + block * 4 + lane / 4;
          upper[768 + block * 16 + lane] = as_type<uint>(ushort2(
              as_type<ushort>(scales[index]), as_type<ushort>(biases[index])));
        }
        if (lane < 12 && block == 0) upper[900 + lane] = 0;
        rest = simd_sum(rest);
        size = simd_sum(size);
        if (lane == 0) {
          parts[block] = rest;
          sizes[block] = size;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          for (uint k = 1; k < 8; ++k) {
            rest += parts[k];
            size += sizes[k];
          }
          // 2^-15 of the term sizes is over four times the rounding error of
          // both fp32 sums; the last factor covers this arithmetic itself.
          const float4 limit =
              (metal::sqrt(rest) + metal::sqrt(size) * 0x1p-15f) * (1.0f + 0x1p-10f);
          *(device float4*)(upper + 896) = limit;
          for (uint r = 0; r < 4; ++r) {
            const float er = limit[r];
            uchar4 q03 = uchar4(0), q47 = uchar4(0);
            if (!metal::isfinite(er)) {
              q03 = uchar4(255);
              q47 = uchar4(255);
            } else if (er > 0.0f) {
              for (uint k = 0; k < 8; ++k) {
                const float erk =
                    (metal::sqrt(parts[k][r]) + metal::sqrt(sizes[k][r]) * 0x1p-15f)
                    * (1.0f + 0x1p-10f);
                uint q = 0u;
                if (erk > 0.0f) {
                  const float ratio = metal::clamp((erk / er) * (1.0f + 0x1p-12f), 0.0f, 1.0f);
                  q = metal::min(255u, metal::max(1u, uint(metal::ceil(ratio * 255.0f))));
                }
                if (k < 4) q03[k] = uchar(q); else q47[k - 4] = uchar(q);
              }
            }
            upper[900 + r * 2] = as_type<uint>(q03);
            upper[900 + r * 2 + 1] = as_type<uint>(q47);
          }
        }
        """

    static let termsSource3 = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        threadgroup float parts[8];
        const device T* v = x + (t * 8 + block) * 256 + lane * 8;
        device float* p = terms + (t * 8 + block) * 288;
        const float4 a = float4(v[0], v[1], v[2], v[3]);
        const float4 b = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2 * lane] = a;
        ((device float4*)p)[2 * lane + 1] = b;
        p[256 + lane] = plane_lane_sum(v);
        const float part = simd_sum(dot(a, a) + dot(b, b));
        if (lane == 0) parts[block] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && block == 0) {
          float total = part;
          for (uint k = 1; k < 8; ++k) total += parts[k];
          const float norm = metal::sqrt(total) * (1.0f + 0x1p-10f);
          // Huge, infinite or NaN: no row may be dropped. Tiny: squares may
          // have been flushed, so keep a floor far below any useful norm.
          const float gnorm = norm < 1.0e15f ? metal::max(norm, 1.0e-15f) : INFINITY;
          norms[t * 9] = gnorm;
          const float inv255 = (1.0f / 255.0f) * (1.0f + 0x1p-12f);
          for (uint k = 0; k < 8; ++k) {
            if (!metal::isfinite(gnorm)) {
              norms[t * 9 + 1 + k] = INFINITY;
            } else {
              const float bk = metal::sqrt(parts[k]) * (1.0f + 0x1p-10f);
              const float safe_bk = bk < 1.0e15f ? metal::max(bk, 1.0e-15f) : INFINITY;
              norms[t * 9 + 1 + k] = safe_bk * inv255;
            }
          }
        }
        // The same for the 3-bit scan: element i of eight divided by 8^i, exactly.
        device float4* scaled = (device float4*)(terms + ((TC + t) * 8 + block) * 288);
        scaled[2 * lane] = a * float4(1.0f, 0x1p-3f, 0x1p-6f, 0x1p-9f);
        scaled[2 * lane + 1] = b * float4(0x1p-12f, 0x1p-15f, 0x1p-18f, 0x1p-21f);
        terms[((TC + t) * 8 + block) * 288 + 256 + lane] = p[256 + lane];
        """

    // guess: the highest partial logit of each tile, as a key.
    static let scanSource3 = """
        constexpr int HALF = (TC == 8) ? 4 : TC;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tile = (TC == 8)
            ? threadgroup_position_in_grid.z
            : (threadgroup_position_in_grid.z * 2 + sg);
        const int base = (TC == 8) ? int(sg) * 4 : 0;
        const uint lane = thread_index_in_simdgroup;
        const device uint* upper = bank + tile * 912;
        const device uint4* factors = (const device uint4*)(upper + 768);
        float4 partial[HALF];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < HALF; ++j) partial[j] = float4(0.0f);
        for (uint k = 0; k < 8; ++k) {
          const uint4 codes = plane_unpack3(upper + k * 96 + lane * 3);
          const uint4 f = factors[k * 4 + lane / 8];
          float4 a[HALF], b[HALF];
          float sums[HALF];
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < HALF; ++j) {
            const device float* p = terms + (uint(TC + base + j) * 8 + k) * 288;
            a[j] = ((const device float4*)p)[2 * lane];
            b[j] = ((const device float4*)p)[2 * lane + 1];
            sums[j] = p[256 + lane];
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            // Each field keeps its place: `terms` holds x divided by its power of 8.
            const float4 lo = float4(codes[r] & uint4(7u, 56u, 448u, 3584u));
            const float4 hi = float4(codes[r] & uint4(28672u, 229376u, 1835008u, 14680064u));
            const ushort2 pair = as_type<ushort2>(f[r]);
            const float s = float(as_type<T>(pair.x));
            const float s8 = 8.0f * s;
            const float mid = float(as_type<T>(pair.y)) + 3.5f * s;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < HALF; ++j) {
              partial[j][r] += s8 * (dot(lo, a[j]) + dot(hi, b[j])) + mid * sums[j];
            }
          }
        }
        const float4 reach = *(const device float4*)(upper + 896);
        const int ids = metal::min(4, LIMIT - int(tile) * 4);
        uint2 qwords[4];
        if (BLOCK_BOUND && lane == 0) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            qwords[r] = uint2(upper[900 + r * 2], upper[900 + r * 2 + 1]);
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < HALF; ++j) {
          const int t = base + j;
          const float4 sums = simd_sum(partial[j]);
          if (lane != 0) continue;
          const float gnorm = norms[t * 9];
          float4 eff = float4(gnorm);
          if (BLOCK_BOUND && metal::isfinite(gnorm)) {
            const float4 bn03 = float4(
                norms[t * 9 + 1], norms[t * 9 + 2], norms[t * 9 + 3], norms[t * 9 + 4]);
            const float4 bn47 = float4(
                norms[t * 9 + 5], norms[t * 9 + 6], norms[t * 9 + 7], norms[t * 9 + 8]);
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 4; ++r) {
              const float b = dot(float4(as_type<uchar4>(qwords[r].x)), bn03)
                  + dot(float4(as_type<uchar4>(qwords[r].y)), bn47);
              eff[r] = metal::min(gnorm, b);
            }
          }
          const float4 top = sums + reach * eff;
          uint most = 0, likely = 0;
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            if (r < ids) {
              most = metal::max(most, plane_key(bfloat(top[r])));
              likely = metal::max(likely, plane_key(bfloat(sums[r])));
            }
          }
          limits[tile * TC + t] = ushort(most);
          guess[tile * TC + t] = ushort(likely);
        }
        """

    static let seedSource3 = """
        const uint t = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const uint tile = 65535u - (best[t] & 65535u);
        const device float* row_terms = terms + uint(t) * 8u * 288u;
        uint key = 0;
        if (tile * 4 < uint(LIMIT)) {
          float result[1][4] = {};
          plane_exact3<T, 1, TILES>(bank, row_terms, tile, 1u, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int r = 0; r < ids; ++r) {
            const T value = T(simd_sum(result[0][r]));
            if (plane_finite(value)) key = metal::max(key, plane_key(value));
          }
        }
        const int draft_id = drafts[t];
        if (draft_id >= 0 && uint(draft_id) < uint(LIMIT)) {
          const uint draft_tile = uint(draft_id) >> 2;
          if (draft_tile != tile) {
            float result[1][4] = {};
            plane_exact3<T, 1, TILES>(bank, row_terms, draft_tile, 1u, lane, result);
            const int ids = metal::min(4, LIMIT - int(draft_tile) * 4);
            for (int r = 0; r < ids; ++r) {
              const T value = T(simd_sum(result[0][r]));
              if (plane_finite(value)) key = metal::max(key, plane_key(value));
            }
          }
        }
        if (lane == 0) seeds[t] = key;
        """

    static let rescueSource3 = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z;
        uint wanted = 0;
        const uint mine = first + lane * uint(GROUPS);
        if (lane < uint(SPAN) && mine * 4 < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[mine * TC + t]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0 ? 1u << lane : 0u);
        if (hits == 0) return;
        if (lane == 0) {
          atomic_fetch_add_explicit(&state[TC * 5], popcount(hits), memory_order_relaxed);
        }
        while (hits != 0) {
          const uint at = ctz(hits);
          hits &= hits - 1;
          const uint tile = first + at * uint(GROUPS);
          const uint open = simd_shuffle(wanted, ushort(at));
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          constexpr int HALF = (TC == 8) ? 4 : TC;
          constexpr int HALVES = (TC == 8) ? 2 : 1;
          for (int h = 0; h < HALVES; ++h) {
            const int base = h * 4;
            const uint subOpen = (TC == 8) ? ((open >> base) & 0xFu) : open;
            if (subOpen == 0) continue;
            float result[HALF][4] = {};
            plane_exact3<T, HALF, TILES>(
                bank, terms + uint(base) * 8u * 288u, tile, subOpen, lane, result);
            for (int j = 0; j < HALF; ++j) {
              if ((subOpen & (1u << j)) == 0) continue;
              const int t = base + j;
              for (int r = 0; r < ids; ++r) {
                const T value = T(simd_sum(result[j][r]));
                if (lane != 0) continue;
                if (!plane_finite(value)) {
                  atomic_store_explicit(&state[TC * 4 + t], 1u, memory_order_relaxed);
                  continue;
                }
                const uint id = tile * 4 + uint(r);
                const uint key = plane_key(value);
                if (key < seeds[t]) continue;
                atomic_fetch_max_explicit(&state[t * 4 + id / 65536u],
                    (key << 16) | (65535u - id % 65536u), memory_order_relaxed);
              }
            }
          }
        }
        """
}
