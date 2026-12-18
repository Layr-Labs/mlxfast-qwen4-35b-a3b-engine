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
    /// V3 upper tile with 16-bit exact factor codes (1,024 codes, 64 uints of
    /// 128 uint16 factor codes, 16 uints of 8 half4 block bounds = 4,416 B).
    static let upperStrideF16 = 1_104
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
    /// V3 4-bit path: drops the 127 MB lower plane (exact rescue reads the
    /// checkpoint directly), pre-scales half2 factors, uses 8-block Cauchy-Schwarz
    /// bounds, qwen4_lane_sum reductions, and fuses part_best (seeded by val_hat)
    /// into scan. Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_V3=0`.
    static let v3Enabled: Bool = {
        guard bits == 4 else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_V3"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// V3 half-precision dot-product scan (`dot(half4, half4)` per 8-weight lane
    /// with FP32 accumulation and a proven `7 * 2^-11 = 0x1.cp-9f` rounding term
    /// in the 8-block Cauchy-Schwarz bound). Cuts 4-row scan ALU in half so 2/3/4
    /// rows all become DRAM-bound and unlocks the 16-bit factor bank (-15.9 MB).
    /// Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_H4=0` restores exact stock V3 FP32 scan.
    static let v3H4Enabled: Bool = {
        guard v3Enabled else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_H4"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// 16-bit exact factor encoding for `v3H4` (decoded once per tile into
    /// `threadgroup half2` memory, shrinking the V3 bank from 290.0 MB to
    /// 274.1 MB). Falls back automatically to 32-bit factors if any pair is
    /// inexact. Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_H4_F16=0`.
    static let v3H4F16Enabled: Bool = {
        guard v3H4Enabled else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_H4_F16"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Tiles one SIMD group of the 3-bit rescue looks at, far apart in the
    /// vocabulary because survivors come in clusters.
    static let rescueSpan3 = 16

    private static let mode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = !["0", "false", "off", "no"].contains(mode)
    private static let logRounds: Bool =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_LOG"] == "1"

    private struct Route {
        let terms: MLXFast.MLXFastKernel.Launch
        let scan: MLXFast.MLXFastKernel.Launch
        let top: MLXFast.MLXFastKernel.Launch?
        let seeds: MLXFast.MLXFastKernel.Launch
        let rescue: MLXFast.MLXFastKernel.Launch
        let merge: MLXFast.MLXFastKernel.Launch

        private static let noSeedsLock = NSLock()
        nonisolated(unsafe) private static var noSeedsCache: [Int: MLXArray] = [:]

        private static func normalizedSeeds(_ seedTokens: MLXArray?, rows: Int) -> MLXArray {
            if let seedTokens, seedTokens.dtype == .int32 {
                if seedTokens.ndim == 1, seedTokens.dim(0) == rows { return seedTokens }
                if seedTokens.ndim == 2, seedTokens.dim(0) == 1, seedTokens.dim(1) == rows {
                    return seedTokens.reshaped([rows])
                }
            }
            return noSeedsLock.withLock {
                if let cached = noSeedsCache[rows] { return cached }
                let arr = MLXArray(Array(repeating: Int32(-1), count: rows))
                noSeedsCache[rows] = arr
                return arr
            }
        }

        /// `[tokens, flags, state]`, or empty when a launch is unavailable.
        func run(
            _ x: MLXArray, _ planes: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray? = nil
        ) -> [MLXArray] {
            let prepared = terms([x])
            if let top {
                guard prepared.count == 2,
                    case let scanned = scan([prepared[0], prepared[1], planes]),
                    let limits = scanned.first, let guess = scanned.last,
                    let best = top([guess]).first,
                    let bar = seeds([prepared[0], best, planes]).first,
                    let state = rescue([prepared[0], limits, bar, planes]).first
                else { return [] }
                let out = merge([state])
                return out.count == 2 ? [out[0], out[1], state] : []
            }
            let seedHint = Self.normalizedSeeds(seedTokens, rows: x.dim(1))
            guard prepared.count == 4, sources.count == 3,
                case let scanned = scan([prepared[1], prepared[2], prepared[3], planes]),
                scanned.count == 2,
                let bar = seeds([
                    prepared[0], scanned[1], seedHint, sources[0], sources[1], sources[2],
                ]).first,
                let state = rescue([prepared[0], scanned[0], bar, sources[0], sources[1], sources[2]]).first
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

    /// Greedy tokens and non-finite flags (`[W]` int32 each) of a verify
    /// window `x [1, W, 2048]`: the values of `CBv2ParallelArgMax.pick` on the full head's logits below
    /// `limit`. nil where the full head must run.
    func pick(_ linear: Linear?, x: MLXArray, limit: Int)
        -> (tokens: MLXArray, nonFinite: MLXArray)?
    {
        pick(linear, x: x, limit: limit, seedTokens: nil)
    }

    /// Draft-seeded overload: `seedTokens` (`[W]` or `[1, W]` int32; `<0` or `>=limit`
    /// ignored) provides exact lower-bound candidate IDs for `seedV3` pruning.
    func pick(_ linear: Linear?, x: MLXArray, limit: Int, seedTokens: MLXArray?)
        -> (tokens: MLXArray, nonFinite: MLXArray)?
    {
        guard let head = linear as? QuantizedLinear, let biases = head.biases,
            x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048, x.dtype == .bfloat16,
            let bank = lock.withLock({ checked }), bank.limit == limit,
            let route = bank.routes[x.dim(1)], bank.stream == .default,
            Self.identities([head.weight, head.scales, biases]) == bank.identities,
            admitted()
        else { return nil }
        let out = route.run(x, bank.planes, bank.sources, seedTokens: seedTokens)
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
                    busy = count > Self.busyTiles ? busy + 1 : 0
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
            let v3 = !split && Self.v3Enabled
            var h4 = v3 && Self.v3H4Enabled
            var h4F16 = false
            var planes: MLXArray? = nil
            if h4, Self.v3H4F16Enabled, let pkF16 = Self.packV3H4F16, Self.scanV3H4F16Kernel != nil {
                let packed = pkF16(
                    sources, grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
                    outputShapes: [[Self.tiles * Self.upperStrideF16], [Self.tiles * 8]],
                    outputDTypes: [.uint32, .uint32])
                if packed.count == 2 {
                    let inexact = packed[1].sum()
                    try error.check()
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    try checkedEval(packed[0], inexact)
                    let badCount = inexact.item(UInt32.self)
                    FileHandle.standardError.write(Data(
                        ("[qwen4-plane-head-h4] 16-bit factors: \(badCount) inexact pairs"
                            + "\(badCount == 0 ? ", served (274.1 MB)" : ", fell back to 32-bit factors")\n").utf8))
                    if badCount == 0 {
                        planes = packed[0]
                        h4F16 = true
                    }
                }
            }
            if planes == nil {
                if h4 && (Self.packV3H4 == nil || Self.scanV3H4Kernel == nil) { h4 = false }
                let packKernel = split
                    ? Self.pack3
                    : (v3 ? (h4 ? (Self.packV3H4 ?? Self.packV3) : Self.packV3) : Self.pack)
                let stride = split
                    ? Self.upperStride3 + Self.lowerStride3
                    : (v3 ? Self.upperStride : Self.upperStride + Self.lowerStride)
                guard let packed = packKernel(
                    sources, grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
                    outputShapes: [[Self.tiles * stride]],
                    outputDTypes: [.uint32]
                ).first else { return nil }
                try error.check()
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                try checkedEval(packed)
                planes = packed
            }
            guard let planes else { return nil }

            var routes: [Int: Route] = [:]
            for rows in 2 ... 4 {
                var route = split
                    ? Self.route3(rows: rows, limit: limit)
                    : (v3
                        ? Self.routeV3(rows: rows, limit: limit, h4: h4, h4F16: h4F16)
                        : Self.route(rows: rows, limit: limit))
                try error.check()
                let probes = Self.probes(rows: rows, limit: limit, sources: sources)
                // K2: the new seed / rescue launches against today's V3 route,
                // every output (tokens, flags, the whole scan state) bit for bit
                // on every probe; any difference keeps today's route. Two and three
                // rows only: at four rows (copied text) the base's form was faster.
                if v3, rows < 4, Self.k2SeedWide || Self.k2RescueSplit {
                    let k2 = Self.routeV3(rows: rows, limit: limit, k2: true, h4: h4, h4F16: h4F16)
                    try error.check()
                    var same = true
                    for x in probes {
                        let a = route.run(x, planes, sources)
                        let b = k2.run(x, planes, sources)
                        guard a.count == 3, b.count == 3 else {
                            same = false
                            break
                        }
                        let eq = zip(a, b).map { all($0.0 .== $0.1) }
                        try error.check()
                        try checkedEval(eq)
                        if !eq.allSatisfy({ $0.item(Bool.self) }) {
                            same = false
                            break
                        }
                    }
                    FileHandle.standardError.write(Data(
                        ("[qwen4-k2] plane head v3 rows=\(rows) seed_wide=\(Self.k2SeedWide && Self.seedV3WideKernel != nil) "
                            + "rescue_split=\(Self.k2RescueSplit && Self.rescueV3SplitKernel != nil) "
                            + "\(same ? "bit-exact, served" : "MISMATCH, kept today's route")\n").utf8))
                    if same { route = k2 }
                }
                var same = true
                for (probeIndex, x) in probes.enumerated() {
                    let out = route.run(x, planes, sources)
                    guard out.count == 3,
                        let reference = CBv2ParallelArgMax.pick(
                            full(x).reshaped([rows, Self.n]), validVocab: limit)
                    else {
                        same = false
                        break
                    }
                    // A flagged position commits nothing, so its token is not read.
                    var checks = [
                        all(out[1] .== reference.nonFinite),
                        all((out[0] .== reference.tokens) .|| (reference.nonFinite .!= 0)),
                    ]
                    // Also check draft-seeded execution (exact winner, wrong id, -1, out-of-range)
                    // on representative clear-winner, near-tie, noise, zero, and non-finite probes.
                    if v3, probeIndex < 6 || (probeIndex >= 48 && probeIndex < 54) || probeIndex >= 96 {
                        let seedHint: MLXArray
                        if probeIndex % 3 == 0 {
                            seedHint = reference.tokens
                        } else if probeIndex % 3 == 1 {
                            seedHint = MLXArray((0 ..< rows).map {
                                Int32($0 == rows - 1 ? -1 : ($0 == 0 ? limit : (probeIndex * 131 + $0 * 997) % limit))
                            })
                        } else {
                            seedHint = MLXArray((0 ..< rows).map {
                                Int32($0 % 2 == 0 ? (Self.n - 1) : ((probeIndex * 503 + $0 * 17) % limit))
                            })
                        }
                        let seededOut = route.run(x, planes, sources, seedTokens: seedHint)
                        guard seededOut.count == 3 else {
                            same = false
                            break
                        }
                        checks.append(all(seededOut[1] .== reference.nonFinite))
                        checks.append(
                            all((seededOut[0] .== reference.tokens) .|| (reference.nonFinite .!= 0)))
                    }
                    try error.check()
                    try checkedEval(checks)
                    guard checks.allSatisfy({ $0.item(Bool.self) }) else {
                        same = false
                        break
                    }
                }
                guard same else { continue }
                // The first three probes have a clear winner, as accepted text does.
                let label = split
                    ? "plane head 3 bits rows=\(rows)"
                    : (v3 ? "plane head v3 rows=\(rows)" : "plane head rows=\(rows)")
                let faster = try Self.mode == "force" || Qwen4ExpKernelChoice.preferAlternative(
                    label, outputs: 2
                ) { alternative, i in
                    let x = probes[i]
                    if alternative { return Array(route.run(x, planes, sources).prefix(2)) }
                    guard let picked = CBv2ParallelArgMax.pick(
                        full(x).reshaped([rows, Self.n]), validVocab: limit)
                    else { return [] }
                    return [picked.tokens, picked.nonFinite]
                }
                try error.check()
                if faster { routes[rows] = route }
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
        let tag = Self.bits == 3 ? "3 upper bits, " : (Self.v3Enabled ? "v3 4-bit, " : "")
        FileHandle.standardError.write(
            Data("[qwen4-plane-head] \(tag)selected widths \(bank?.routes.keys.sorted() ?? [])\n".utf8))
    }

    private static func route(rows: Int, limit: Int) -> Route {
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("TILES", tiles),
        ]
        return Route(
            terms: termsKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8, 288], [rows]], outputDTypes: [.float32, .float32]),
            scan: scanKernel.prepare(
                template: shape, grid: (32, 2, (limit + 7) / 8), threadGroup: (32, 2, 1),
                outputShapes: [[(limit + 7) / 8 * 2, rows]], outputDTypes: [.uint16]),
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
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
    }

    /// `k2`: the K2 forms where their switch is on and their text was found.
    private static func routeV3(
        rows: Int, limit: Int, k2: Bool = false, h4: Bool = false, h4F16: Bool = false
    ) -> Route {
        let partCount = (limit + 15) / 16
        let seedWide = k2 && k2SeedWide ? seedV3WideKernel : nil
        let rescueSplit = k2 && k2RescueSplit ? rescueV3SplitKernel : nil
        let scanKernel: MLXFast.MLXFastKernel =
            (h4 && h4F16 ? scanV3H4F16Kernel : nil)
            ?? (h4 ? scanV3H4Kernel : nil)
            ?? scanV3Kernel
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("PART_COUNT", partCount),
        ]
        return Route(
            terms: termsV3Kernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8, 288], [rows, 8, 256], [rows, 8, 32], [rows, 16]],
                outputDTypes: [.float32, .float16, .float32, .float32]),
            scan: scanKernel.prepare(
                template: shape, grid: (32, 4, partCount), threadGroup: (32, 4, 1),
                outputShapes: [[partCount * 4, rows], [partCount, rows]],
                outputDTypes: [.uint16, .uint32]),
            top: nil,
            seeds: (seedWide ?? seedV3Kernel).prepare(
                template: shape,
                grid: (seedWide == nil ? 256 : 1024, 1, rows),
                threadGroup: (seedWide == nil ? 256 : 1024, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32]),
            rescue: (rescueSplit ?? rescueV3Kernel).prepare(
                template: [("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit)],
                grid: (32, rescueSplit == nil ? 1 : 4, (limit + 127) / 128),
                threadGroup: (32, rescueSplit == nil ? 1 : 4, 1),
                outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
            merge: mergeKernel.prepare(
                template: [("TC", rows)],
                grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
    }

    private static func route3(rows: Int, limit: Int) -> Route {
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("TILES", tiles),
        ]
        let groups = ((limit + 3) / 4 + rescueSpan3 - 1) / rescueSpan3
        return Route(
            terms: termsKernel3.prepare(
                template: [("T", DType.bfloat16), ("TC", rows)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[2, rows, 8, 288], [rows]], outputDTypes: [.float32, .float32]),
            scan: scanKernel3.prepare(
                template: shape, grid: (32, 2, (limit + 7) / 8), threadGroup: (32, 2, 1),
                outputShapes: [[(limit + 7) / 8 * 2, rows], [(limit + 7) / 8 * 2, rows]],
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
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]))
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
        inputNames: ["terms", "best", "bank"], outputNames: ["seeds"],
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
          norms[t] = norm < 1.0e15f ? metal::max(norm, 1.0e-15f) : INFINITY;
        }
        """

    /// The best exact logit of the four rows with the highest limit.
    static let seedSource = """
        const uint t = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;
        const uint tile = 65535u - (best[t] & 65535u);
        uint key = 0;
        if (tile * 4 < uint(LIMIT)) {
          float result[TC][4] = {};
          plane_exact<T, TC, TILES>(bank, terms, tile, 1u << t, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int r = 0; r < ids; ++r) {
            const T value = T(simd_sum(result[t][r]));
            if (plane_finite(value)) key = metal::max(key, plane_key(value));
          }
        }
        if (lane == 0) seeds[t] = key;
        """

    // limits: the highest limit of each tile, as an ordered bf16 key.
    static let scanSource = """
        const uint tile = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* upper = bank + tile * 1168;
        const device uint4* factors = (const device uint4*)(upper + 1024);
        float4 partial[TC];
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) partial[t] = float4(0.0f);
        for (uint k = 0; k < 8; ++k) {
          const uint4 codes = ((const device uint4*)(upper + k * 128))[lane];
          const uint4 f = factors[k * 4 + lane / 8];
          float4 a[TC], b[TC];
          float sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device float* p = terms + (uint(t) * 8 + k) * 288;
            a[t] = ((const device float4*)p)[2 * lane];
            b[t] = ((const device float4*)p)[2 * lane + 1];
            sums[t] = p[256 + lane];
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
            for (int t = 0; t < TC; ++t) {
              partial[t][r] += s4 * (dot(lo, a[t]) + dot(hi, b[t])) + mid * sums[t];
            }
          }
        }
        const float4 reach = *(const device float4*)(upper + 1152);
        const int ids = metal::min(4, LIMIT - int(tile) * 4);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          const float4 top = simd_sum(partial[t]) + reach * norms[t];
          if (lane != 0) continue;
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
          float result[TC][4] = {};
          plane_exact<T, TC, TILES>(bank, terms, tile, open, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int t = 0; t < TC; ++t) {
            if ((open & (1u << t)) == 0) continue;
            for (int r = 0; r < ids; ++r) {
              const T value = T(simd_sum(result[t][r]));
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
        inputNames: ["terms", "best", "bank"], outputNames: ["seeds"],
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
          norms[t] = norm < 1.0e15f ? metal::max(norm, 1.0e-15f) : INFINITY;
        }
        // The same for the 3-bit scan: element i of eight divided by 8^i, exactly.
        device float4* scaled = (device float4*)(terms + ((TC + t) * 8 + block) * 288);
        scaled[2 * lane] = a * float4(1.0f, 0x1p-3f, 0x1p-6f, 0x1p-9f);
        scaled[2 * lane + 1] = b * float4(0x1p-12f, 0x1p-15f, 0x1p-18f, 0x1p-21f);
        terms[((TC + t) * 8 + block) * 288 + 256 + lane] = p[256 + lane];
        """

    // guess: the highest partial logit of each tile, as a key.
    static let scanSource3 = """
        const uint tile = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* upper = bank + tile * 912;
        const device uint4* factors = (const device uint4*)(upper + 768);
        float4 partial[TC];
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) partial[t] = float4(0.0f);
        for (uint k = 0; k < 8; ++k) {
          const uint4 codes = plane_unpack3(upper + k * 96 + lane * 3);
          const uint4 f = factors[k * 4 + lane / 8];
          float4 a[TC], b[TC];
          float sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device float* p = terms + (uint(TC + t) * 8 + k) * 288;
            a[t] = ((const device float4*)p)[2 * lane];
            b[t] = ((const device float4*)p)[2 * lane + 1];
            sums[t] = p[256 + lane];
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
            for (int t = 0; t < TC; ++t) {
              partial[t][r] += s8 * (dot(lo, a[t]) + dot(hi, b[t])) + mid * sums[t];
            }
          }
        }
        const float4 reach = *(const device float4*)(upper + 896);
        const int ids = metal::min(4, LIMIT - int(tile) * 4);
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          const float4 sums = simd_sum(partial[t]);
          const float4 top = sums + reach * norms[t];
          if (lane != 0) continue;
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
        uint key = 0;
        if (tile * 4 < uint(LIMIT)) {
          float result[TC][4] = {};
          plane_exact3<T, TC, TILES>(bank, terms, tile, 1u << t, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int r = 0; r < ids; ++r) {
            const T value = T(simd_sum(result[t][r]));
            if (plane_finite(value)) key = metal::max(key, plane_key(value));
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
          float result[TC][4] = {};
          plane_exact3<T, TC, TILES>(bank, terms, tile, open, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int t = 0; t < TC; ++t) {
            if ((open & (1u << t)) == 0) continue;
            for (int r = 0; r < ids; ++r) {
              const T value = T(simd_sum(result[t][r]));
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
        """

    // MARK: V3 4-bit upper-only plane (no lower plane, 8-block CS, lane sums, fused seed candidate).

    private static let headerV3 = header + "\n" + Qwen4ExpLaneSums.header + "\n" + v3Helpers
    private static let packV3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack_v3",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packV3Source, header: headerV3, ensureRowContiguous: true)
    private static let termsV3Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms_v3",
        inputNames: ["x"], outputNames: ["terms", "scan_x", "sums_hat", "meta"],
        source: termsV3Source, header: headerV3, ensureRowContiguous: true)
    private static let scanV3Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan_v3",
        inputNames: ["scan_x", "sums_hat", "meta", "bank"], outputNames: ["limits", "part_best"],
        source: scanV3Source, header: headerV3, ensureRowContiguous: true)
    private static let seedV3Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_seed_v3",
        inputNames: ["terms", "part_best", "seed_tokens", "w", "scales", "biases"],
        outputNames: ["seeds"],
        source: seedV3Source, header: headerV3, ensureRowContiguous: true)
    private static let rescueV3Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_rescue_v3",
        inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"], outputNames: ["state"],
        source: rescueV3Source, header: headerV3, ensureRowContiguous: true, atomicOutputs: true)

    // MARK: K2 head items (each on by default, `=0` keeps today's launch)

    /// K2-1: the V3 rescue with four SIMD groups per 32 tiles. Every group
    /// finds the same survivors; group g scores the hits whose rank is g mod 4,
    /// so a cluster of survivors is scored four at a time instead of one after
    /// another. Each tile's sums are unchanged and the results meet only in
    /// `atomic_fetch_max` / a constant store, so the state is the same bits.
    /// `DARKBLOOM_QWEN4_K2_RESCUE_SPLIT=0` keeps one SIMD group.
    static let k2RescueSplit = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_K2_RESCUE_SPLIT")
    /// K2-2: the V3 seed reduces `part_best` with 1,024 threads instead of 256
    /// (a max, so any order gives the same word).
    /// `DARKBLOOM_QWEN4_K2_SEED_WIDE=0` keeps 256.
    static let k2SeedWide = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_K2_SEED_WIDE")

    static let rescueV3SplitSource: String? = {
        var text = rescueV3Source
        for (old, new) in [
            (
                "const uint lane = thread_index_in_simdgroup;\n",
                "const uint lane = thread_index_in_simdgroup;\nconst uint k2_sg = simdgroup_index_in_threadgroup;\n"
            ),
            ("if (lane == 0u) {\n  atomic_fetch_add_explicit", "if (lane == 0u && k2_sg == 0u) {\n  atomic_fetch_add_explicit"),
            ("while (hits != 0u) {\n", "uint k2_rank = 0u;\nwhile (hits != 0u) {\n"),
            ("hits &= hits - 1u;\n", "hits &= hits - 1u;\nif ((k2_rank++ & 3u) != k2_sg) continue;\n"),
        ] {
            guard text.components(separatedBy: old).count == 2 else { return nil }
            text = text.replacingOccurrences(of: old, with: new)
        }
        return text
    }()

    static let seedV3WideSource: String? = {
        var text = seedV3Source
        for (old, new) in [
            ("threadgroup uint sg_best[8];", "threadgroup uint sg_best[32];"),
            ("i += 256u)", "i += 1024u)"),
            ("simd_max(lane < 8u ? sg_best[lane] : 0u)", "simd_max(sg_best[lane])"),
        ] {
            guard text.components(separatedBy: old).count == 2 else { return nil }
            text = text.replacingOccurrences(of: old, with: new)
        }
        return text
    }()

    private static let rescueV3SplitKernel: MLXFast.MLXFastKernel? = rescueV3SplitSource.map {
        MLXFast.metalKernel(
            name: "qwen4_plane_head_rescue_v3_split4",
            inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"],
            outputNames: ["state"],
            source: $0, header: headerV3, ensureRowContiguous: true, atomicOutputs: true)
    }
    private static let seedV3WideKernel: MLXFast.MLXFastKernel? = seedV3WideSource.map {
        MLXFast.metalKernel(
            name: "qwen4_plane_head_seed_v3_wide",
            inputNames: ["terms", "part_best", "seed_tokens", "w", "scales", "biases"],
            outputNames: ["seeds"],
            source: $0, header: headerV3, ensureRowContiguous: true)
    }

    // MARK: V3 half-precision dot scan + exact 16-bit factor bank (-15.9 MB)

    private static func replacingOnce(_ text: String, _ pairs: [(String, String)]) -> String? {
        var out = text
        for (old, new) in pairs {
            guard out.components(separatedBy: old).count == 2 else { return nil }
            out = out.replacingOccurrences(of: old, with: new)
        }
        return out
    }

    /// Exact 16-bit `(scale, bias)` codec for affine 6-bit groups where
    /// `scale = bf16(-bias / n)` with `n in 29...60` and `bias` exponent in `118...125`.
    private static let f16FactorHelpers = """
        constant float qwen4_head_recip[32] = {
            \((29 ... 60).map { "1.0f / \($0).0f" }.joined(separator: ", "))
        };
        inline float2 qwen4_head_factors(const uint c) {
            const float bias = as_type<float>((((c & 0x7fe0u) << 11) + (118u << 23)) | ((c & 0x8000u) << 16));
            const float s = as_type<float>((as_type<uint>(-bias * qwen4_head_recip[c & 31u]) + 0x8000u) & 0xffff0000u);
            return float2(4.0f * s, bias + 1.5f * s);
        }
        inline uint qwen4_head_code(const ushort scale, const ushort bias) {
            const uint e = (uint(bias) >> 7) & 255u;
            const float n = metal::rint(-float(as_type<bfloat>(bias)) / float(as_type<bfloat>(scale)));
            if (!(n >= 29.0f && n <= 60.0f) || e < 118u || e > 125u) return 65536u;
            const uint c = (uint(bias) & 0x8000u) | ((e - 118u) << 12) | ((uint(bias) & 127u) << 5) | (uint(n) - 29u);
            const float b = float(as_type<bfloat>(bias)), s = float(as_type<bfloat>(scale));
            const float2 f = qwen4_head_factors(c);
            const half hs = half(f.x), hm = half(f.y);
            return (f.x == 4.0f * s && f.y == b + 1.5f * s && isfinite(hs) && isfinite(hm)) ? c : 65536u;
        }
        """

    private static let headerV3F16 = headerV3 + "\n" + f16FactorHelpers + "\n"

    /// Proven bound for half-precision lane dots (`dot(half4, half4) + dot(half4, half4)`)
    /// with FP32 accumulation: input `half` rounding (`2^-11`) plus up to 5 binary16
    /// ops (`gamma_5 * (1 + 2^-11) < 5.02 * 2^-11`), conservatively bounded by
    /// `7 * 2^-11 = 0x1.cp-9f` plus subnormal floor `0x1p-19f`.
    private static let packV3H4Source: String? = replacingOnce(packV3Source, [
        (
            "const float4 bound = (metal::sqrt(rest) + metal::sqrt(hi_sq) * 0x1p-11f\n"
                + "      + metal::sqrt(size) * 0x1p-14f) * (1.0f + 0x1p-9f);",
            "const float4 bound = (metal::sqrt(rest) + metal::sqrt(hi_sq) * 0x1.cp-9f\n"
                + "      + metal::sqrt(size) * 0x1p-14f + 0x1p-19f) * (1.0f + 0x1p-9f);"
        ),
    ])

    private static let packV3H4F16Source: String? = packV3H4Source.flatMap {
        replacingOnce($0, [
            ("bank + tile * 1168u;", "bank + tile * 1104u;"),
            (
                "uint4 high = uint4(0);",
                "uint4 high = uint4(0);\nuint bad_cnt = 0u;"
            ),
            (
                "  const float s = float(scales[idx]);\n"
                    + "  const float b = float(biases[idx]);\n"
                    + "  upper[1024u + block * 16u + lane] =\n"
                    + "      as_type<uint>(half2(half(4.0f * s), half(b + 1.5f * s)));",
                "  const uint code = qwen4_head_code(as_type<ushort>(scales[idx]), as_type<ushort>(biases[idx]));\n"
                    + "  if (code > 65535u) bad_cnt = 1u;\n"
                    + "  ((device ushort*)(upper + 1024u))[block * 16u + lane] = ushort(code & 65535u);"
            ),
            (
                "rest = simd_sum(rest);",
                "bad_cnt = simd_sum(bad_cnt);\nrest = simd_sum(rest);"
            ),
            (
                "  ((device half4*)(upper + 1152u))[block] = hb;",
                "  ((device half4*)(upper + 1088u))[block] = hb;\n  bad[tile * 8u + block] = bad_cnt;"
            ),
        ])
    }

    private static let scanV3H4Source: String? = replacingOnce(scanV3Source, [
        (
            "      const float4 lo = float4(c & uchar4(15));\n"
                + "      const float4 hi = float4(c >> uchar4(4));\n"
                + "      const half2 sm = as_type<half2>(f[r]);\n"
                + "      const float s4 = float(sm.x);\n"
                + "      const float mid = float(sm.y);\n"
                + "      _Pragma(\"clang loop unroll(full)\")\n"
                + "      for (int t = 0; t < TC; ++t) {\n"
                + "        partial[t][r] += s4 * (dot(lo, float4(a[t])) + dot(hi, float4(b[t])))\n"
                + "            + mid * sums[t];\n"
                + "      }",
            "      const half4 lo = half4(c & uchar4(15));\n"
                + "      const half4 hi = half4(c >> uchar4(4));\n"
                + "      const half2 sm = as_type<half2>(f[r]);\n"
                + "      const float s4 = float(sm.x);\n"
                + "      const float mid = float(sm.y);\n"
                + "      _Pragma(\"clang loop unroll(full)\")\n"
                + "      for (int t = 0; t < TC; ++t) {\n"
                + "        const half d = dot(lo, a[t]) + dot(hi, b[t]);\n"
                + "        partial[t][r] += s4 * float(d) + mid * sums[t];\n"
                + "      }"
        ),
    ])

    private static let scanV3H4F16Source: String? = scanV3H4Source.flatMap {
        replacingOnce($0, [
            ("threadgroup uint tg_words[TC][4];", "threadgroup uint tg_words[TC][4];\nthreadgroup half2 tg_fac[512];"),
            ("bank + tile * 1168u;", "bank + tile * 1104u;"),
            (
                "const device uint4* factors = (const device uint4*)(upper + 1024u);",
                "const device ushort4* codes16 = (const device ushort4*)(upper + 1024u);\n"
                    + "  threadgroup half2* factors = tg_fac + sg * 128u;\n"
                    + "  {\n"
                    + "    const ushort4 c4 = codes16[lane];\n"
                    + "    _Pragma(\"clang loop unroll(full)\")\n"
                    + "    for (uint r = 0; r < 4; ++r) {\n"
                    + "      const float2 fm = qwen4_head_factors(uint(c4[r]));\n"
                    + "      factors[lane * 4u + r] = half2(half(fm.x), half(fm.y));\n"
                    + "    }\n"
                    + "  }\n"
                    + "  simdgroup_barrier(mem_flags::mem_threadgroup);"
            ),
            ("const uint4 f = factors[k * 4u + lane / 8u];", "const threadgroup half2* f = factors + (k * 4u + lane / 8u) * 4u;"),
            ("const half2 sm = as_type<half2>(f[r]);", "const half2 sm = f[r];"),
            ("(upper + 1152u);", "(upper + 1088u);"),
        ])
    }

    private static let packV3H4: MLXFast.MLXFastKernel? = packV3H4Source.map {
        MLXFast.metalKernel(
            name: "qwen4_plane_head_pack_v3_h4",
            inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
            source: $0, header: headerV3, ensureRowContiguous: true)
    }
    private static let packV3H4F16: MLXFast.MLXFastKernel? = packV3H4F16Source.map {
        MLXFast.metalKernel(
            name: "qwen4_plane_head_pack_v3_h4_f16",
            inputNames: ["w", "scales", "biases"], outputNames: ["bank", "bad"],
            source: $0, header: headerV3F16, ensureRowContiguous: true)
    }
    private static let scanV3H4Kernel: MLXFast.MLXFastKernel? = scanV3H4Source.map {
        MLXFast.metalKernel(
            name: "qwen4_plane_head_scan_v3_h4",
            inputNames: ["scan_x", "sums_hat", "meta", "bank"], outputNames: ["limits", "part_best"],
            source: $0, header: headerV3, ensureRowContiguous: true)
    }
    private static let scanV3H4F16Kernel: MLXFast.MLXFastKernel? = scanV3H4F16Source.map {
        MLXFast.metalKernel(
            name: "qwen4_plane_head_scan_v3_h4_f16",
            inputNames: ["scan_x", "sums_hat", "meta", "bank"], outputNames: ["limits", "part_best"],
            source: $0, header: headerV3F16, ensureRowContiguous: true)
    }

    private static let v3Helpers = """
        inline half plane_half_up(float v) {
            if (!(v > 0.0f)) return half(0.0h);
            if (v >= 65504.0f || !isfinite(v)) return half(INFINITY);
            half h = half(v);
            if (float(h) < v) h = as_type<half>(ushort(as_type<ushort>(h) + 1u));
            return h;
        }

        inline void plane_fragments_raw(ulong bits, thread float* wf) {
            for (int i = 0; i < 2; ++i) {
                uint q[4];
                for (int j = 0; j < 4; ++j) q[j] = uint(bits >> (6 * (4 * i + j))) & 63u;
                thread float* w6 = wf + 6 * i;
                w6[0] = q[0];
                w6[1] = (q[1] & 3u) << 6;
                w6[2] = q[1] >> 2;
                w6[3] = (q[2] & 15u) << 4;
                w6[4] = q[2] >> 4;
                w6[5] = q[3] << 2;
            }
        }

        // Single-token 4-row exact 6-bit tile evaluation (0 B register spill in seed).
        template <typename T>
        inline void plane_exact_tile_1t_raw(
            const device uint* w, const device T* scales, const device T* biases,
            const device float* terms, uint tile, uint t, uint lane,
            thread float (&result)[4]
        ) {
            const device ushort* base_w = (const device ushort*)w + tile * 4u * 768u + lane * 3u;
            for (uint k = 0; k < 8; ++k) {
                const device float* p = terms + (t * 8u + k) * 288u;
                float xt[8];
                for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
                plane_scale(xt);
                const float sum = p[256u + lane];
                const device ushort* src = base_w + k * 96u;
                for (uint r = 0; r < 4; ++r) {
                    const device ushort* v = src + r * 768u;
                    const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
                    float wf[12];
                    plane_fragments_raw(bits, wf);
                    const uint idx = (tile * 4u + r) * 32u + k * 4u + lane / 8u;
                    result[r] += plane_dot(wf, xt, float(scales[idx]), float(biases[idx]), sum);
                }
            }
        }

        // Single-row exact 6-bit logit for draft token seeding directly from checkpoint.
        template <typename T>
        inline float plane_exact_row_raw(
            const device uint* w, const device T* scales, const device T* biases,
            const device float* terms, uint row_id, uint t, uint lane
        ) {
            const device ushort* base_w = (const device ushort*)w + row_id * 768u + lane * 3u;
            float acc = 0.0f;
            for (uint k = 0; k < 8; ++k) {
                const device ushort* v = base_w + k * 96u;
                const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
                float wf[12];
                plane_fragments_raw(bits, wf);
                const uint idx = row_id * 32u + k * 4u + lane / 8u;
                const device float* p = terms + (t * 8u + k) * 288u;
                float xt[8];
                for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
                plane_scale(xt);
                acc += plane_dot(wf, xt, float(scales[idx]), float(biases[idx]), p[256u + lane]);
            }
            return simd_sum(acc);
        }

        // Exact 6-bit packed-head partials directly from checkpoint weights (zero lower plane).
        template <typename T, int TC>
        inline void plane_exact_raw(
            const device uint* w, const device T* scales, const device T* biases,
            const device float* terms, uint tile, uint open, uint lane,
            thread float (&result)[TC][4]
        ) {
            const device ushort* base_w = (const device ushort*)w + tile * 4u * 768u + lane * 3u;
            for (uint k = 0; k < 8; ++k) {
                const device ushort* src = base_w + k * 96u;
                float wf[4][12], sc[4], bi[4];
                for (uint r = 0; r < 4; ++r) {
                    const device ushort* v = src + r * 768u;
                    const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
                    plane_fragments_raw(bits, wf[r]);
                    const uint idx = (tile * 4u + r) * 32u + k * 4u + lane / 8u;
                    sc[r] = float(scales[idx]);
                    bi[r] = float(biases[idx]);
                }
                for (int t = 0; t < TC; ++t) {
                    if ((open & (1u << t)) == 0) continue;
                    const device float* p = terms + (uint(t) * 8u + k) * 288u;
                    float xt[8];
                    for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
                    plane_scale(xt);
                    const float sum = p[256u + lane];
                    for (int r = 0; r < 4; ++r) {
                        result[t][r] += plane_dot(wf[r], xt, sc[r], bi[r], sum);
                    }
                }
            }
        }
        """

    private static let packV3Source = """
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        device uint* upper = bank + tile * 1168u;
        const device ushort* src = (const device ushort*)w
            + tile * 4u * 768u + block * 96u + lane * 3u;
        uint4 high = uint4(0);
        float4 rest = float4(0.0f);
        float4 hi_sq = float4(0.0f);
        float4 size = float4(0.0f);
        for (uint r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768u;
          const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
          const uint idx = (tile * 4u + r) * 32u + block * 4u + lane / 8u;
          const float s_raw = float(scales[idx]);
          const float b_raw = float(biases[idx]);
          const half h_s4 = half(4.0f * s_raw);
          const half h_mid = half(b_raw + 1.5f * s_raw);
          const float s4_h = float(h_s4);
          const float mid_h = float(h_mid);
          if (!isfinite(h_s4) || !isfinite(h_mid)) { rest[r] = INFINITY; }
          for (uint i = 0; i < 8; ++i) {
            const uint q = uint(bits >> (6 * i)) & 63u;
            const uint hi = q >> 2;
            high[r] |= hi << (8 * (i % 4) + 4 * (i / 4));
            const float w_ex = float(q) * s_raw + b_raw;
            const float w_ap = float(hi) * s4_h + mid_h;
            const float d = metal::abs(w_ex - w_ap) + metal::abs(mid_h - b_raw) * 0.015625f;
            rest[r] += d * d;
            const float wh = metal::abs(float(hi) * s4_h);
            hi_sq[r] += wh * wh;
            const float a = 63.0f * metal::abs(s_raw) + metal::abs(b_raw);
            size[r] += a * a;
          }
        }
        ((device uint4*)(upper + block * 128u))[lane] = high;
        if (lane < 16u) {
          const uint idx = (tile * 4u + lane % 4u) * 32u + block * 4u + lane / 4u;
          const float s = float(scales[idx]);
          const float b = float(biases[idx]);
          upper[1024u + block * 16u + lane] =
              as_type<uint>(half2(half(4.0f * s), half(b + 1.5f * s)));
        }
        rest = simd_sum(rest);
        hi_sq = simd_sum(hi_sq);
        size = simd_sum(size);
        if (lane == 0u) {
          const float4 bound = (metal::sqrt(rest) + metal::sqrt(hi_sq) * 0x1p-11f
              + metal::sqrt(size) * 0x1p-14f) * (1.0f + 0x1p-9f);
          half4 hb;
          for (uint r = 0; r < 4; ++r) hb[r] = plane_half_up(bound[r]);
          ((device half4*)(upper + 1152u))[block] = hb;
        }
        """

    private static let termsV3Source = """
        const uint t = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint block = simdgroup_index_in_threadgroup;
        threadgroup float parts[8];
        threadgroup float tg_inv[1];
        const device T* v = x + (t * 8u + block) * 256u + lane * 8u;
        device float* p = terms + (t * 8u + block) * 288u;
        const float4 a = float4(v[0], v[1], v[2], v[3]);
        const float4 b = float4(v[4], v[5], v[6], v[7]);
        ((device float4*)p)[2u * lane] = a;
        ((device float4*)p)[2u * lane + 1u] = b;
        const float lsum = plane_lane_sum(v);
        p[256u + lane] = lsum;
        const float part = simd_sum(dot(a, a) + dot(b, b));
        if (lane == 0u) parts[block] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float tot = parts[0];
          for (uint k = 1; k < 8; ++k) tot += parts[k];
          const float norm = metal::sqrt(tot) * (1.0f + 0x1p-10f);
          const bool ok = isfinite(norm) && norm < 1.0e15f;
          const float sn = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
          const float inv = (ok && tot > 0.0f) ? (1.0f / sn) : 0.0f;
          tg_inv[0] = inv;
          for (uint k = 0; k < 8; ++k) {
            meta[t * 16u + k] = ok ? (metal::sqrt(metal::max(parts[k], 0.0f)) * inv + 1.0e-5f) : 1.0f;
          }
          meta[t * 16u + 8u] = sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = tg_inv[0];
        device half4* hx = (device half4*)(scan_x + (t * 8u + block) * 256u);
        hx[2u * lane] = half4(a * inv);
        hx[2u * lane + 1u] = half4(b * inv);
        sums_hat[(t * 8u + block) * 32u + lane] = lsum * inv;
        """

    private static let scanV3Source = """
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tg = threadgroup_position_in_grid.z;
        const uint tile = tg * 4u + sg;
        threadgroup uint tg_words[TC][4];
        if (tile * 4u < uint(LIMIT)) {
          const device uint* upper = bank + tile * 1168u;
          const device uint4* factors = (const device uint4*)(upper + 1024u);
          float partial[TC][4];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            partial[t][0] = 0.0f; partial[t][1] = 0.0f;
            partial[t][2] = 0.0f; partial[t][3] = 0.0f;
          }
          for (uint k = 0; k < 8; ++k) {
            const uint4 codes = ((const device uint4*)(upper + k * 128u))[lane];
            const uint4 f = factors[k * 4u + lane / 8u];
            half4 a[TC], b[TC];
            float sums[TC];
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              const device half4* hx = (const device half4*)(scan_x + (uint(t) * 8u + k) * 256u);
              a[t] = hx[2u * lane];
              b[t] = hx[2u * lane + 1u];
              sums[t] = sums_hat[(uint(t) * 8u + k) * 32u + lane];
            }
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 4; ++r) {
              const uchar4 c = as_type<uchar4>(codes[r]);
              const float4 lo = float4(c & uchar4(15));
              const float4 hi = float4(c >> uchar4(4));
              const half2 sm = as_type<half2>(f[r]);
              const float s4 = float(sm.x);
              const float mid = float(sm.y);
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                partial[t][r] += s4 * (dot(lo, float4(a[t])) + dot(hi, float4(b[t])))
                    + mid * sums[t];
              }
            }
          }
          const device half* reach_h = (const device half*)(upper + 1152u);
          const uint ids = uint(metal::min(4, LIMIT - int(tile) * 4));
          constexpr int LS = (TC <= 2) ? 8 : 16;
          float flat[LS];
          _Pragma("clang loop unroll(full)")
          for (int i = 0; i < LS; ++i) flat[i] = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            for (int r = 0; r < 4; ++r) flat[t * 4 + r] = partial[t][r];
          }
          const float val_hat = qwen4_lane_sum<LS>(flat, lane);
          const uint t_me = lane >> 2u;
          const uint r_me = lane & 3u;
          uint key_r = 0u, seed_r = 0u;
          if (lane < uint(TC * 4) && r_me < ids) {
            const device float* mt = meta + t_me * 16u;
            const float norm_t = mt[8u];
            float top_r;
            if (isfinite(norm_t)) {
              float err = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (uint b = 0; b < 8; ++b) err += float(reach_h[b * 4u + r_me]) * mt[b];
              top_r = (val_hat + err) * norm_t;
              seed_r = plane_key(bfloat(val_hat * norm_t));
            } else {
              top_r = INFINITY;
            }
            key_r = plane_key(bfloat(top_r));
          }
          key_r = metal::max(key_r, simd_shuffle_down(key_r, 2));
          key_r = metal::max(key_r, simd_shuffle_down(key_r, 1));
          seed_r = metal::max(seed_r, simd_shuffle_down(seed_r, 2));
          seed_r = metal::max(seed_r, simd_shuffle_down(seed_r, 1));
          if ((lane & 3u) == 0u && t_me < uint(TC)) {
            limits[tile * uint(TC) + t_me] = ushort(key_r);
            tg_words[t_me][sg] = (seed_r << 16) | (65535u - tile);
          }
        } else if (lane < uint(TC)) {
          limits[tile * uint(TC) + lane] = 0;
          tg_words[lane][sg] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < uint(TC)) {
          part_best[tg * uint(TC) + lane] = metal::max(
              metal::max(tg_words[lane][0], tg_words[lane][1]),
              metal::max(tg_words[lane][2], tg_words[lane][3]));
        }
        """

    private static let seedV3Source = """
        const uint t = threadgroup_position_in_grid.z;
        const uint tid_x = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup uint sg_best[8];
        uint bw = 0u;
        for (uint i = tid_x; i < uint(PART_COUNT); i += 256u) {
          bw = metal::max(bw, part_best[i * uint(TC) + t]);
        }
        bw = simd_max(bw);
        if (lane == 0u) sg_best[sg] = bw;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
        const uint tw = simd_max(lane < 8u ? sg_best[lane] : 0u);
        const uint tile = 65535u - (tw & 65535u);
        uint key = 0u;
        if (tile * 4u < uint(LIMIT)) {
          float result[4] = {};
          plane_exact_tile_1t_raw<T>(w, scales, biases, terms, tile, t, lane, result);
          const float val = qwen4_lane_sum<4>(result, lane);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          uint k_me = 0u;
          if (int(lane) < ids) {
            const T value = T(val);
            if (plane_finite(value)) k_me = plane_key(value);
          }
          k_me = metal::max(k_me, simd_shuffle_down(k_me, 2));
          k_me = metal::max(k_me, simd_shuffle_down(k_me, 1));
          key = k_me;
        }
        const int draft_id = seed_tokens[t];
        if (draft_id >= 0 && draft_id < LIMIT && (uint(draft_id) >> 2u) != tile) {
          const float dval = plane_exact_row_raw<T>(w, scales, biases, terms, uint(draft_id), t, lane);
          const T dv = T(dval);
          if (plane_finite(dv)) key = metal::max(key, plane_key(dv));
        }
        if (lane == 0u) seeds[t] = key;
        """

    private static let rescueV3Source = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z * 32u;
        uint wanted = 0u;
        if ((first + lane) * 4u < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[(first + lane) * uint(TC) + uint(t)]) >= seeds[t]) wanted |= 1u << t;
          }
        }
        uint hits = simd_or(wanted != 0u ? 1u << lane : 0u);
        if (hits == 0u) return;
        if (lane == 0u) {
          atomic_fetch_add_explicit(&state[TC * 5], popcount(hits), memory_order_relaxed);
        }
        while (hits != 0u) {
          const uint at = ctz(hits);
          hits &= hits - 1u;
          const uint tile = first + at;
          const uint open = simd_shuffle(wanted, ushort(at));
          float result[TC][4] = {};
          plane_exact_raw<T, TC>(w, scales, biases, terms, tile, open, lane, result);
          const int ids = metal::min(4, LIMIT - int(tile) * 4);
          for (int t = 0; t < TC; ++t) {
            if ((open & (1u << t)) == 0u) continue;
            const float val = qwen4_lane_sum<4>(result[t], lane);
            if (int(lane) < ids) {
              const T value = T(val);
              if (!plane_finite(value)) {
                atomic_store_explicit(&state[TC * 4 + t], 1u, memory_order_relaxed);
                continue;
              }
              const uint id = tile * 4u + lane;
              const uint key = plane_key(value);
              if (key < seeds[t]) continue;
              atomic_fetch_max_explicit(&state[t * 4 + int(id >> 16)],
                  (key << 16) | (65535u - (id & 65535u)), memory_order_relaxed);
            }
          }
        }
        """
}
