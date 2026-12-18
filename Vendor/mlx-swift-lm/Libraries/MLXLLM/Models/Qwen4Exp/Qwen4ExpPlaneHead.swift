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
    /// V3 4-bit tile with 16-bit exact factors: 1,024 codes, 64 uints (128
    /// ushort factor codes), 16 uints (8 half4 reach bounds) = 4,416 B (64 B aligned).
    static let upperStrideF16 = 1_104
    static let lowerStride = 512
    /// The same for three upper bits: 768 codes, 128 factors, 4 limits, padding.
    static let upperStride3 = 912
    static let lowerStride3 = 768
    /// Survivor tiles (of 62,020) above which a round counts as wasted. The
    /// 3-bit scan reads less, so it can afford more of them.
    static let busyTiles = bits == 3 ? 12_000 : 9_000
    /// Upper bits: 4 (default) or 3 (`DARKBLOOM_QWEN4_PLANE_HEAD_BITS=3` legacy 2-plane).
    static let bits: Int =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_BITS"]?
        .trimmingCharacters(in: .whitespacesAndNewlines) == "3" ? 3 : 4
    /// V3 4-bit path: drops the 127 MB lower plane (exact rescue reads the
    /// checkpoint directly), pre-scales half2 factors, uses 8-block Cauchy-Schwarz
    /// bounds, qwen4_lane_sum reductions, draft seeding, and fuses part_best
    /// into scan. Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_V3=0`.
    static let v3Enabled: Bool = {
        guard bits == 4 else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_V3"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Exact FP16 `half4` inner-dot for 4-bit V3 scan (raced against FP32 at
    /// load, conservative Higham bound `0x1.4p-8f` + `0x1p-15f`/block subnormal
    /// slack). Kill: `DARKBLOOM_QWEN4_PLANE_HEAD_FP16=0`.
    static let fp16Enabled: Bool = {
        guard v3Enabled else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_FP16"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Paired 8-row Metal 4.1 NAX `fp4_e2m1` screening scan for adjacent copied
    /// windows (`window A + window B` scored in one ~259 MB `lm_head` pass
    /// instead of two 290 MB 4-row passes, saving ~321 MB DRAM per pair and
    /// eliminating the short round's head work). Kill:
    /// `DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8=0`.
    static let pair8Enabled: Bool = {
        guard v3Enabled else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    private static func parseTileMode(_ mode: String) -> Int? {
        switch mode {
        case "tg64": return 64
        case "tg128": return 128
        case "tg256": return 256
        default: return nil
        }
    }
    /// Single-window Metal 4.1 NAX `fp4_e2m1` screening (`rows = 2, 3, 4`) reusing
    /// the shared NAX bank (`0 B` extra RAM). `=0` off; `=force|tg64|tg128|tg256`.
    private static let singleNaxMode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_SINGLE_NAX"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let singleNaxEnabled: Bool =
        v3Enabled && !["0", "false", "off", "no"].contains(singleNaxMode)
    static let singleNaxForced: Bool =
        singleNaxEnabled && (singleNaxMode == "force" || parseTileMode(singleNaxMode) != nil)
    /// Optimized static-extent TG-epilogue NAX scan for `pair8` (`tg64`/`tg128`/`tg256`),
    /// opt-in only (`=1|tg64|tg128|tg256`); default keeps `8116e99d`'s proven `coop64` scan.
    private static let pair8OptMode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_PAIR8_OPT"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let pair8OptEnabled: Bool =
        pair8Enabled && (["1", "true", "on", "yes", "force"].contains(pair8OptMode)
            || parseTileMode(pair8OptMode) != nil)
    /// 16-bit exact factor encoding for 4-bit V3 (`290.0 -> 274.1 MB`, `-5.5%`),
    /// self-verified 0-inexact at load with automatic fallback to 32-bit factors.
    /// `DARKBLOOM_QWEN4_PLANE_V3_F16=0` turns it off; `=force` skips FP16-vs-FP32 race.
    private static let v3F16Mode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_V3_F16"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let v3F16Enabled: Bool =
        v3Enabled && !["0", "false", "off", "no"].contains(v3F16Mode)
    static let v3F16Forced: Bool = v3F16Enabled && v3F16Mode == "force"
    /// Tiles one SIMD group of the 3-bit rescue looks at, far apart in the
    /// vocabulary because survivors come in clusters.
    static let rescueSpan3 = 16

    private static let mode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = !["0", "false", "off", "no"].contains(mode)
    private static let logRounds: Bool =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_LOG"] == "1"

    private struct NAXBank {
        let wNAX: MLXArray
        let rowScale: MLXArray
        let bounds: MLXArray
    }

    private struct Route {
        let terms: MLXFast.MLXFastKernel.Launch
        let scan: MLXFast.MLXFastKernel.Launch
        let top: MLXFast.MLXFastKernel.Launch?
        let seeds: MLXFast.MLXFastKernel.Launch
        let rescue: MLXFast.MLXFastKernel.Launch
        let merge: MLXFast.MLXFastKernel.Launch
        var nax: NAXBank? = nil

        private static let noSeedsLock = NSLock()
        nonisolated(unsafe) private static var noSeedsCache: [Int: MLXArray] = [:]

        fileprivate static func normalizedSeeds(_ seedTokens: MLXArray?, rows: Int) -> MLXArray {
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
            _ x: MLXArray, _ planes: MLXArray?, _ sources: [MLXArray], seedTokens: MLXArray? = nil
        ) -> [MLXArray] {
            let prepared = terms([x])
            if let top {
                guard let planes, prepared.count == 2,
                    case let scanned = scan([prepared[0], prepared[1], planes]),
                    let limits = scanned.first, let guess = scanned.last,
                    let best = top([guess]).first,
                    let bar = seeds([prepared[0], best, planes]).first,
                    let state = rescue([prepared[0], limits, bar, planes]).first
                else { return [] }
                let out = merge([state])
                return out.count == 2 ? [out[0], out[1], state] : []
            }
            guard sources.count == 3 else { return [] }
            let scanned: [MLXArray]
            if let nax {
                guard prepared.count == 3 else { return [] }
                scanned = scan([prepared[1], prepared[2], nax.wNAX, nax.rowScale, nax.bounds])
            } else {
                guard let planes, prepared.count == 4 else { return [] }
                scanned = scan([prepared[1], prepared[2], prepared[3], planes])
            }
            let seedHint = Self.normalizedSeeds(seedTokens, rows: x.dim(1))
            guard scanned.count == 2,
                let bar = seeds([
                    prepared[0], scanned[1], seedHint, sources[0], sources[1], sources[2],
                ]).first,
                let state = rescue([prepared[0], scanned[0], bar, sources[0], sources[1], sources[2]]).first
            else { return [] }
            let out = merge([state])
            return out.count == 2 ? [out[0], out[1], state] : []
        }
    }

    private struct Pair8 {
        let nax: NAXBank
        let terms: MLXFast.MLXFastKernel.Launch
        let scan: MLXFast.MLXFastKernel.Launch
        let seeds: MLXFast.MLXFastKernel.Launch
        let rescue: MLXFast.MLXFastKernel.Launch
        let merge: MLXFast.MLXFastKernel.Launch

        /// `[tokensA, flagsA, tokensB, flagsB, state]`, or empty on error.
        func run(
            _ a: MLXArray, _ b: MLXArray, _ sources: [MLXArray], seedTokens: MLXArray? = nil
        ) -> [MLXArray] {
            let prepared = terms([a, b])
            let seedHint = Route.normalizedSeeds(seedTokens, rows: 8)
            guard prepared.count == 3, sources.count == 3,
                case let scanned = scan([
                    prepared[1], prepared[2], nax.wNAX, nax.rowScale, nax.bounds,
                ]),
                scanned.count == 2,
                let bar = seeds([
                    prepared[0], scanned[1], seedHint, sources[0], sources[1], sources[2],
                ]).first,
                let state = rescue([prepared[0], scanned[0], bar, sources[0], sources[1], sources[2]]).first
            else { return [] }
            let out = merge([state])
            return out.count == 4 ? [out[0], out[1], out[2], out[3], state] : []
        }
    }

    private struct Bank {
        let sources: [MLXArray]
        let identities: [UInt]
        let stream: StreamOrDevice
        let planes: MLXArray?
        let limit: Int
        let routes: [Int: Route]
        let pair8: Pair8?
        let f16Factors: Bool
    }

    private let lock = NSLock()
    private var checked: Bank?
    /// The scan state of the last call, read once it is available.
    private var last: (state: MLXArray, rows: Int)?
    private var busy = 0
    private var pause = 0
    /// Isolated survivor-pause state for the 8-row paired NAX route so a busy
    /// 8-row window never pauses 2/3/4-row routes or double-decrements `pause`.
    private var lastPair8: MLXArray?
    private var pair8Busy = 0
    private var pair8Pause = 0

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
    /// ignored) are scored exactly from the 6-bit checkpoint alongside the scan's top
    /// candidate tile to raise `bar[t]` before rescue while staying 100% bit-exact.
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

    /// Checks whether the 8-row paired NAX route is active for `limit` and
    /// admitted by its isolated survivor-count gate (consuming one pause tick
    /// if paused), before the caller constructs Window B's final mixer graph.
    func admitPair8(limit: Int) -> Bool {
        lock.withLock {
            guard let bank = checked, bank.limit == limit, bank.pair8 != nil, bank.stream == .default
            else { return false }
            if let state = lastPair8 {
                var ready = false
                if _mlx_array_is_available(&ready, state.ctx) == 0, ready {
                    lastPair8 = nil
                    let count = Int(state.asArray(UInt32.self)[40])
                    pair8Busy = count > Self.busyTiles * 2 ? pair8Busy + 1 : 0
                    if Self.logRounds {
                        FileHandle.standardError.write(
                            Data("[qwen4-plane-head] rows=8 survivor tiles=\(count)\n".utf8))
                    }
                    if pair8Busy >= 3 {
                        pair8Busy = 0
                        pair8Pause = 32
                    }
                }
            }
            guard pair8Pause > 0 else { return true }
            pair8Pause -= 1
            return false
        }
    }

    /// Greedy tokens and non-finite flags (`[4]` int32 each) for two adjacent
    /// 4-row verify windows (`a`, `b`: `[1, 4, 2048]` BF16 each) scored in one
    /// shared 8-row Metal 4.1 NAX screening + exact 6-bit rescue pass.
    /// Caller checks `admitPair8(limit:)` first.
    func pickPair8(
        _ linear: Linear?, a: MLXArray, b: MLXArray, limit: Int, seedTokens: MLXArray? = nil
    ) -> (a: (tokens: MLXArray, nonFinite: MLXArray), b: (tokens: MLXArray, nonFinite: MLXArray))? {
        guard let head = linear as? QuantizedLinear, let biases = head.biases,
            a.ndim == 3, a.dim(0) == 1, a.dim(1) == 4, a.dim(2) == 2048, a.dtype == .bfloat16,
            b.ndim == 3, b.dim(0) == 1, b.dim(1) == 4, b.dim(2) == 2048, b.dtype == .bfloat16,
            let bank = lock.withLock({ checked }), bank.limit == limit,
            let pair8 = bank.pair8, bank.stream == .default,
            Self.identities([head.weight, head.scales, biases]) == bank.identities
        else { return nil }
        let out = pair8.run(a, b, bank.sources, seedTokens: seedTokens)
        guard out.count == 5 else { return nil }
        lock.withLock { lastPair8 = out[4] }
        return ((out[0], out[1]), (out[2], out[3]))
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
            let useFP16Bank = v3 && Self.fp16Enabled
            let packTemplate: [(String, any KernelTemplateArg)] =
                v3 ? [("FP16", useFP16Bank)] : []
            var useF16Bank = false
            var builtPlanes: MLXArray?
            if v3 && Self.v3F16Enabled {
                let packedF16 = Self.packV3F16(
                    sources, template: packTemplate,
                    grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
                    outputShapes: [[Self.tiles * Self.upperStrideF16], [Self.tiles]],
                    outputDTypes: [.uint32, .uint32])
                if packedF16.count == 2 {
                    let inexactSum = packedF16[1].sum()
                    try error.check()
                    CBv2DeferredHostFill.resolveBeforeEvaluation()
                    try checkedEval(packedF16[0], inexactSum)
                    let inexactCount = inexactSum.item(Int.self)
                    if inexactCount == 0 {
                        builtPlanes = packedF16[0]
                        useF16Bank = true
                        FileHandle.standardError.write(Data(
                            "[qwen4-plane-head-f16] 16-bit factors: 0 inexact pairs, served (274.1 MB)\n"
                                .utf8))
                    } else {
                        FileHandle.standardError.write(Data(
                            "[qwen4-plane-head-f16] 16-bit factors: \(inexactCount) inexact pairs, fallback\n"
                                .utf8))
                    }
                }
            }
            if builtPlanes == nil {
                let packKernel = split ? Self.pack3 : (v3 ? Self.packV3 : Self.pack)
                let stride = split
                    ? Self.upperStride3 + Self.lowerStride3
                    : (v3 ? Self.upperStride : Self.upperStride + Self.lowerStride)
                guard let fallbackPlanes = packKernel(
                    sources, template: packTemplate,
                    grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
                    outputShapes: [[Self.tiles * stride]],
                    outputDTypes: [.uint32]
                ).first else { return nil }
                try error.check()
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                try checkedEval(fallbackPlanes)
                builtPlanes = fallbackPlanes
            }
            guard let planes = builtPlanes else { return nil }

            let wantPair8 = v3 && Self.pair8Enabled && Qwen4ExpHCPrefillNax.available
                && Qwen4ExpCopyPrefix.enabledByEnvironment
                && Qwen4ExpCopyPrefix.adjacentLayers > 0
                && Qwen4ExpCopyPrefix.pairLast
            let wantSingleNAX = v3 && Self.singleNaxEnabled && Qwen4ExpHCPrefillNax.available
            let sharedNAX: NAXBank? = (wantPair8 || wantSingleNAX) ? Self.packNAXBank(sources) : nil
            var bestSingleTileN: Int? = nil

            var routes: [Int: Route] = [:]
            for rows in [4, 3, 2] {
                var route = split
                    ? Self.route3(rows: rows, limit: limit)
                    : (v3
                        ? Self.routeV3(rows: rows, limit: limit, f16Factors: useF16Bank)
                        : Self.route(rows: rows, limit: limit))
                try error.check()
                let probes = Self.probes(rows: rows, limit: limit, sources: sources)
                // K2: the new seed / rescue launches against today's V3 route,
                // every output (tokens, flags, the whole scan state) bit for bit
                // on every probe; any difference keeps today's route. Two and three
                // rows only: at four rows (copied text) the base's form was faster.
                var useK2 = false
                if v3, rows < 4, Self.k2SeedWide || Self.k2RescueSplit {
                    let k2 = Self.routeV3(
                        rows: rows, limit: limit, k2: true, f16Factors: useF16Bank)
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
                        ("[qwen4-k2] plane head v3 rows=\(rows) "
                            + "seed_wide=\(Self.k2SeedWide && Self.seedV3WideKernel != nil) "
                            + "rescue_split=\(Self.k2RescueSplit && Self.rescueV3SplitKernel != nil) "
                            + "\(same ? "bit-exact, served" : "MISMATCH, kept today's route")\n").utf8))
                    if same {
                        route = k2
                        useK2 = true
                    }
                }
                var refCache: [Int: (tokens: MLXArray, nonFinite: MLXArray)] = [:]
                func verifyAgainstFull(_ candidate: Route) throws -> Bool {
                    for (probeIndex, x) in probes.enumerated() {
                        let out = candidate.run(x, planes, sources)
                        let reference: (tokens: MLXArray, nonFinite: MLXArray)
                        if let cached = refCache[probeIndex] {
                            reference = cached
                        } else {
                            guard let picked = CBv2ParallelArgMax.pick(
                                full(x).reshaped([rows, Self.n]), validVocab: limit)
                            else { return false }
                            try error.check()
                            try checkedEval(picked.tokens, picked.nonFinite)
                            refCache[probeIndex] = picked
                            reference = picked
                        }
                        guard out.count == 3 else { return false }
                        // A flagged position commits nothing, so its token is not read.
                        var checks = Self.checkTokens(out[0], out[1], ref: reference)
                        // Also check draft-seeded execution (exact winner, wrong id, -1,
                        // out-of-range) on clear-winner, near-tie, noise, zero, and non-finite probes.
                        if v3, probeIndex < 6 || (probeIndex >= 48 && probeIndex < 54) || probeIndex >= 96 {
                            let seedHint = Self.probeSeedHint(
                                probeIndex: probeIndex, rows: rows, limit: limit,
                                referenceTokens: reference.tokens)
                            let seededOut = candidate.run(x, planes, sources, seedTokens: seedHint)
                            guard seededOut.count == 3 else { return false }
                            checks.append(contentsOf: Self.checkTokens(seededOut[0], seededOut[1], ref: reference))
                        }
                        try error.check()
                        try checkedEval(checks)
                        guard checks.allSatisfy({ $0.item(Bool.self) }) else { return false }
                    }
                    return true
                }
                var forcedFP16Used = false
                if useF16Bank, useFP16Bank, Self.v3F16Forced {
                    let fp16Route = Self.routeV3(
                        rows: rows, limit: limit, k2: useK2, fp16: true, f16Factors: true)
                    try error.check()
                    if try verifyAgainstFull(fp16Route) {
                        route = fp16Route
                        forcedFP16Used = true
                        FileHandle.standardError.write(Data(
                            "[qwen4-plane-head] v3 fp16+f16 rows=\(rows) bit-exact, forced\n".utf8))
                    } else {
                        FileHandle.standardError.write(Data(
                            "[qwen4-plane-head] v3 fp16+f16 rows=\(rows) MISMATCH, kept fp32\n".utf8))
                    }
                }
                if !forcedFP16Used {
                    guard try verifyAgainstFull(route) else { continue }
                    if useFP16Bank, useF16Bank || rows >= 3 {
                        let fp16Route = Self.routeV3(
                            rows: rows, limit: limit, k2: useK2, fp16: true, f16Factors: useF16Bank)
                        try error.check()
                        let fp16Tag = useF16Bank ? "fp16+f16" : "fp16"
                        if try verifyAgainstFull(fp16Route) {
                            let useFP16 = try Qwen4ExpKernelChoice.preferAlternative(
                                "plane head v3 \(fp16Tag) rows=\(rows)", outputs: 2,
                                trials: 16, cutoff: 0.99
                            ) { alternative, i in
                                Array((alternative ? fp16Route : route).run(probes[i], planes, sources).prefix(2))
                            }
                            try error.check()
                            FileHandle.standardError.write(Data(
                                "[qwen4-plane-head] v3 \(fp16Tag) rows=\(rows) bit-exact, \(useFP16 ? "selected" : "kept fp32")\n"
                                    .utf8))
                            if useFP16 { route = fp16Route }
                        } else {
                            FileHandle.standardError.write(Data(
                                "[qwen4-plane-head] v3 \(fp16Tag) rows=\(rows) MISMATCH, kept fp32\n".utf8))
                        }
                    }
                }
                if let sharedNAX, wantSingleNAX {
                    if let naxPicked = Self.qualifySingleNAX(
                        rows: rows, limit: limit, nax: sharedNAX, k2: useK2,
                        preferredTileN: bestSingleTileN, probes: probes, refCache: refCache,
                        incumbent: route, planes: planes, sources: sources)
                    {
                        if bestSingleTileN == nil { bestSingleTileN = naxPicked.tileN }
                        if let naxRoute = naxPicked.route { route = naxRoute }
                    }
                }
                // The first three probes have a clear winner, as accepted text does.
                let label = split
                    ? "plane head 3 bits rows=\(rows)"
                    : (v3 ? (useF16Bank ? "plane head v3 f16 rows=\(rows)" : "plane head v3 rows=\(rows)") : "plane head rows=\(rows)")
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
            var pair8: Pair8? = nil
            if wantPair8, let sharedNAX, let route4 = routes[4] {
                pair8 = Self.preparePair8(
                    nax: sharedNAX, sources: sources, planes: planes,
                    route4: route4, limit: limit, full: full)
            }
            let keepPlanes = routes.values.contains { $0.nax == nil }
            return Bank(
                sources: sources, identities: ids, stream: .default,
                planes: keepPlanes ? planes : nil, limit: limit,
                routes: routes, pair8: pair8, f16Factors: useF16Bank)
        }
        lock.withLock {
            checked = bank
            last = nil
            busy = 0
            pause = 0
            lastPair8 = nil
            pair8Busy = 0
            pair8Pause = 0
        }
        let tag = Self.bits == 3
            ? "3 upper bits, "
            : (Self.v3Enabled ? (bank?.f16Factors == true ? "v3 4-bit f16, " : "v3 4-bit, ") : "")
        var naxWidths: [Int] = []
        if let rMap = bank?.routes {
            for w in rMap.keys.sorted() {
                if rMap[w]?.nax != nil { naxWidths.append(w) }
            }
        }
        let naxNote = naxWidths.isEmpty ? "" : " (single-nax=\(naxWidths))"
        FileHandle.standardError.write(
            Data("[qwen4-plane-head] \(tag)selected widths \(bank?.routes.keys.sorted() ?? [])\(naxNote)\n".utf8))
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
        rows: Int, limit: Int, k2: Bool = false, fp16: Bool = false, f16Factors: Bool = false
    ) -> Route {
        let partCount = (limit + 15) / 16
        let seedWide = k2 && k2SeedWide ? seedV3WideKernel : nil
        let rescueSplit = k2 && k2RescueSplit ? rescueV3SplitKernel : nil
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("PART_COUNT", partCount),
        ]
        let scanKernelForMode = f16Factors
            ? (fp16 ? scanV3FP16F16Kernel : scanV3F16Kernel)
            : (fp16 ? scanV3FP16Kernel : scanV3Kernel)
        return Route(
            terms: termsV3Kernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8, 288], [rows, 8, 256], [rows, 8, 32], [rows, 16]],
                outputDTypes: [.float32, .float16, .float32, .float32]),
            scan: scanKernelForMode.prepare(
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

    // MARK: V3 4-bit upper-only plane (no lower plane, 8-block CS, FP16 inner-dot, draft-seeded).

    private static let headerV3 = header + "\n" + Qwen4ExpLaneSums.header + "\n" + v3Helpers + "\n"
    private static let headerV3F16 = headerV3 + v3F16Helpers + "\n"
    private static let packV3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack_v3",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packV3Source, header: headerV3, ensureRowContiguous: true)
    private static let packV3F16 = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack_v3_f16",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank", "tile_inexact"],
        source: packV3F16Source, header: headerV3F16, ensureRowContiguous: true)
    private static let termsV3Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms_v3",
        inputNames: ["x"], outputNames: ["terms", "scan_x", "sums_hat", "meta"],
        source: termsV3Source, header: headerV3, ensureRowContiguous: true)
    private static let scanV3Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan_v3",
        inputNames: ["scan_x", "sums_hat", "meta", "bank"], outputNames: ["limits", "part_best"],
        source: makeScanV3Source(fp16: false, f16Factors: false), header: headerV3,
        ensureRowContiguous: true)
    private static let scanV3FP16Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan_v3_fp16",
        inputNames: ["scan_x", "sums_hat", "meta", "bank"], outputNames: ["limits", "part_best"],
        source: makeScanV3Source(fp16: true, f16Factors: false), header: headerV3,
        ensureRowContiguous: true)
    private static let scanV3F16Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan_v3_f16",
        inputNames: ["scan_x", "sums_hat", "meta", "bank"], outputNames: ["limits", "part_best"],
        source: makeScanV3Source(fp16: false, f16Factors: true), header: headerV3F16,
        ensureRowContiguous: true)
    private static let scanV3FP16F16Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan_v3_fp16_f16",
        inputNames: ["scan_x", "sums_hat", "meta", "bank"], outputNames: ["limits", "part_best"],
        source: makeScanV3Source(fp16: true, f16Factors: true), header: headerV3F16,
        ensureRowContiguous: true)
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

    /// 16-bit exact factor codec (`s == bf16(-b / n)` for `n in [29, 60]`):
    /// bit 15 = bias sign, bits 14..12 = `b_exp - 118` (`[118..125]`),
    /// bits 11..5 = bias mantissa, bits 4..0 = `n - 29`.
    private static let v3F16Helpers = """
        constant float kPlaneRcp[32] = {
            1.0f / 29.0f, 1.0f / 30.0f, 1.0f / 31.0f, 1.0f / 32.0f,
            1.0f / 33.0f, 1.0f / 34.0f, 1.0f / 35.0f, 1.0f / 36.0f,
            1.0f / 37.0f, 1.0f / 38.0f, 1.0f / 39.0f, 1.0f / 40.0f,
            1.0f / 41.0f, 1.0f / 42.0f, 1.0f / 43.0f, 1.0f / 44.0f,
            1.0f / 45.0f, 1.0f / 46.0f, 1.0f / 47.0f, 1.0f / 48.0f,
            1.0f / 49.0f, 1.0f / 50.0f, 1.0f / 51.0f, 1.0f / 52.0f,
            1.0f / 53.0f, 1.0f / 54.0f, 1.0f / 55.0f, 1.0f / 56.0f,
            1.0f / 57.0f, 1.0f / 58.0f, 1.0f / 59.0f, 1.0f / 60.0f
        };

        inline half2 plane_decode_f16(ushort code) {
            const ushort bu = (code & 0x8000u)
                | (ushort((code >> 5u) & 0x03ffu) + ushort(118u << 7u));
            const float b = as_type<float>(uint(bu) << 16u);
            const float s = float(bfloat(-b * kPlaneRcp[code & 31u]));
            return half2(half(4.0f * s), half(b + 1.5f * s));
        }
        """

    /// 4-bit V3 packer with 16-bit exact factor codes (`1,104 uints = 4,416 B`
    /// per 4-row tile, `274.1 MB` total) + per-tile exactness self-verification.
    private static let packV3F16Source = """
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        threadgroup uint tg_bad[8];
        device uint* upper = bank + tile * 1104u;
        const device ushort* src = (const device ushort*)w
            + tile * 4u * 768u + block * 96u + lane * 3u;
        uint4 high = uint4(0);
        float4 rest = float4(0.0f), hi_sq = float4(0.0f), size = float4(0.0f);
        for (uint r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768u;
          const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
          const uint idx = (tile * 4u + r) * 32u + block * 4u + lane / 8u;
          const float s_raw = float(scales[idx]), b_raw = float(biases[idx]);
          const half h_s4 = half(4.0f * s_raw), h_mid = half(b_raw + 1.5f * s_raw);
          const float s4_h = float(h_s4), mid_h = float(h_mid);
          if (!isfinite(h_s4) || !isfinite(h_mid) || (FP16 && metal::abs(s4_h) > 0.03125f)) {
            rest[r] = INFINITY;
          }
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
        uint bad = 0u;
        if (lane < 16u) {
          const uint idx = (tile * 4u + lane % 4u) * 32u + block * 4u + lane / 4u;
          const bfloat sb = scales[idx], bb = biases[idx];
          const float s = float(sb), b = float(bb);
          const half h_s4 = half(4.0f * s), h_mid = half(b + 1.5f * s);
          const ushort bu = as_type<ushort>(bb);
          const uint bexp = (uint(bu) >> 7u) & 0xffu;
          ushort code = 0u;
          bool exact = false;
          if (bexp >= 118u && bexp <= 125u && isfinite(s) && s != 0.0f
              && isfinite(h_s4) && isfinite(h_mid)
              && (!FP16 || metal::abs(float(h_s4)) <= 0.03125f)) {
            const int nc = int(metal::rint(-b / s));
            const ushort base_code = (bu & 0x8000u)
                | ushort((bexp - 118u) << 12u)
                | ushort((bu & 0x7fu) << 5u);
            const uint want_bits = as_type<uint>(half2(h_s4, h_mid));
            for (int delta = 0; delta < 3; ++delta) {
              const int cand = nc + (delta == 0 ? 0 : (delta == 1 ? -1 : 1));
              if (cand < 29 || cand > 60) continue;
              const ushort try_code = base_code | ushort(cand - 29);
              const half2 dec = plane_decode_f16(try_code);
              if (as_type<uint>(dec) == want_bits) {
                code = try_code;
                exact = true;
                break;
              }
            }
          }
          ((device ushort*)(upper + 1024u))[block * 16u + lane] = code;
          if (!exact) bad = 1u;
        }
        bad = simd_sum(bad);
        if (lane == 0u) tg_bad[block] = bad;
        rest = simd_sum(rest); hi_sq = simd_sum(hi_sq); size = simd_sum(size);
        if (lane == 0u) {
          const float hi_fac = FP16 ? 0x1.4p-8f : 0x1p-11f;
          const float4 bound = (metal::sqrt(rest) + metal::sqrt(hi_sq) * hi_fac
              + metal::sqrt(size) * 0x1p-14f) * (1.0f + 0x1p-9f);
          half4 hb;
          for (uint r = 0; r < 4; ++r) hb[r] = plane_half_up(bound[r]);
          ((device half4*)(upper + 1088u))[block] = hb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          uint tot = 0u;
          for (uint k = 0; k < 8u; ++k) tot += tg_bad[k];
          tile_inexact[tile] = tot;
        }
        """

    /// 4-bit V3 upper-only packer (`FP16`: conservative Higham bound `0x1.4p-8f`
    /// and `|s4_h| <= 0.03125f` guard certifying exact FP16 `half4` inner-dot).
    private static let packV3Source = """
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        device uint* upper = bank + tile * 1168u;
        const device ushort* src = (const device ushort*)w
            + tile * 4u * 768u + block * 96u + lane * 3u;
        uint4 high = uint4(0);
        float4 rest = float4(0.0f), hi_sq = float4(0.0f), size = float4(0.0f);
        for (uint r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768u;
          const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
          const uint idx = (tile * 4u + r) * 32u + block * 4u + lane / 8u;
          const float s_raw = float(scales[idx]), b_raw = float(biases[idx]);
          const half h_s4 = half(4.0f * s_raw), h_mid = half(b_raw + 1.5f * s_raw);
          const float s4_h = float(h_s4), mid_h = float(h_mid);
          if (!isfinite(h_s4) || !isfinite(h_mid) || (FP16 && metal::abs(s4_h) > 0.03125f)) {
            rest[r] = INFINITY;
          }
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
          const float s = float(scales[idx]), b = float(biases[idx]);
          upper[1024u + block * 16u + lane] =
              as_type<uint>(half2(half(4.0f * s), half(b + 1.5f * s)));
        }
        rest = simd_sum(rest); hi_sq = simd_sum(hi_sq); size = simd_sum(size);
        if (lane == 0u) {
          const float hi_fac = FP16 ? 0x1.4p-8f : 0x1p-11f;
          const float4 bound = (metal::sqrt(rest) + metal::sqrt(hi_sq) * hi_fac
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
          const bool ok = isfinite(norm) && norm < 1.0e15f && tot > 0.0f;
          const float sn = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
          const float inv = ok ? (1.0f / sn) : 0.0f;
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

    private static func makeScanV3Source(fp16: Bool, f16Factors: Bool) -> String {
        let unpack = fp16
            ? """
              const half4 lo = half4(c & uchar4(15));
              const half4 hi = half4(c >> uchar4(4));
              """
            : """
              const float4 lo = float4(c & uchar4(15));
              const float4 hi = float4(c >> uchar4(4));
              """
        let accum = fp16
            ? """
              const half d8 = dot(lo, a[t]) + dot(hi, b[t]);
              partial[t][r] = fma(s4, float(d8), fma(mid, sums[t], partial[t][r]));
              """
            : """
              partial[t][r] += s4 * (dot(lo, float4(a[t])) + dot(hi, float4(b[t])))
                  + mid * sums[t];
              """
        // Additive subnormal slack: 8 blocks x 0x1p-15f = 0x1p-12f for FP16 inner-dot.
        let errInit = fp16 ? "0x1p-12f" : "0.0f"
        let tgFacDecl = f16Factors ? "threadgroup half2 tg_fac[4][128];" : ""
        let tileSetup = f16Factors
            ? """
              const device uint* upper = bank + tile * 1104u;
              const ushort4 c4 = ((const device ushort4*)(upper + 1024u))[lane];
              tg_fac[sg][lane * 4u + 0u] = plane_decode_f16(c4.x);
              tg_fac[sg][lane * 4u + 1u] = plane_decode_f16(c4.y);
              tg_fac[sg][lane * 4u + 2u] = plane_decode_f16(c4.z);
              tg_fac[sg][lane * 4u + 3u] = plane_decode_f16(c4.w);
              simdgroup_barrier(mem_flags::mem_threadgroup);
              """
            : """
              const device uint* upper = bank + tile * 1168u;
              const device uint4* factors = (const device uint4*)(upper + 1024u);
              """
        let factorPrep = f16Factors
            ? "const uint fbase = k * 16u + (lane >> 3u) * 4u;"
            : "const uint4 f = factors[k * 4u + lane / 8u];"
        let factorLoad = f16Factors
            ? "const half2 sm = tg_fac[sg][fbase + uint(r)];"
            : "const half2 sm = as_type<half2>(f[r]);"
        let reachOffset = f16Factors ? "1088u" : "1152u"
        return """
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tg = threadgroup_position_in_grid.z;
            const uint tile = tg * 4u + sg;
            threadgroup uint tg_words[TC][4];
            \(tgFacDecl)
            if (tile * 4u < uint(LIMIT)) {
              \(tileSetup)
              float partial[TC][4];
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                partial[t][0] = 0.0f; partial[t][1] = 0.0f;
                partial[t][2] = 0.0f; partial[t][3] = 0.0f;
              }
              for (uint k = 0; k < 8; ++k) {
                const uint4 codes = ((const device uint4*)(upper + k * 128u))[lane];
                \(factorPrep)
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
                  \(unpack)
                  \(factorLoad)
                  const float s4 = float(sm.x), mid = float(sm.y);
                  _Pragma("clang loop unroll(full)")
                  for (int t = 0; t < TC; ++t) {
                    \(accum)
                  }
                }
              }
              const device half* reach_h = (const device half*)(upper + \(reachOffset));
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
              const uint t_me = lane >> 2u, r_me = lane & 3u;
              uint key_r = 0u, seed_r = 0u;
              if (lane < uint(TC * 4) && r_me < ids) {
                const device float* mt = meta + t_me * 16u;
                const float norm_t = mt[8u];
                float top_r;
                if (isfinite(norm_t)) {
                  float err = \(errInit);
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
    }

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

    // MARK: Metal 4.1 NAX fp4_e2m1 screening (shared single-window rows=2..4 + paired 8-row)

    private static func probeSeedHint(
        probeIndex: Int, rows: Int, limit: Int, referenceTokens: MLXArray
    ) -> MLXArray {
        if probeIndex % 3 == 0 { return referenceTokens }
        var ids: [Int32] = []
        ids.reserveCapacity(rows)
        for r in 0 ..< rows {
            let v: Int
            if probeIndex % 3 == 1 {
                v = r == rows - 1 ? -1 : (r == 0 ? limit : (probeIndex * 131 + r * 997) % limit)
            } else {
                v = r % 2 == 0 ? (Self.n - 1) : ((probeIndex * 503 + r * 17) % limit)
            }
            ids.append(Int32(v))
        }
        return MLXArray(ids)
    }

    private static func checkTokens(
        _ tokens: MLXArray, _ flags: MLXArray,
        ref: (tokens: MLXArray, nonFinite: MLXArray)
    ) -> [MLXArray] {
        [
            all(flags .== ref.nonFinite),
            all((tokens .== ref.tokens) .|| (ref.nonFinite .!= 0)),
        ]
    }

    private static func packNAXBank(_ sources: [MLXArray]) -> NAXBank? {
        try? withError { error -> NAXBank? in
            let packed = packNAXFP4Kernel(
                sources,
                grid: (32, 8, Self.n), threadGroup: (32, 8, 1),
                outputShapes: [[Self.n, 1024], [Self.n], [Self.n, 8]],
                outputDTypes: [.uint8, .float32, .float16])
            guard packed.count == 3 else { return nil }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(packed)
            return NAXBank(wNAX: packed[0], rowScale: packed[1], bounds: packed[2])
        }
    }

    private static func routeSingleNAX(
        rows: Int, limit: Int, nax: NAXBank, tileN: Int, k2: Bool
    ) -> Route {
        let pc = (limit + tileN - 1) / tileN
        let limTiles = max(Self.tiles, pc * (tileN / 4))
        let rescueSplit = k2 && k2RescueSplit ? rescueV3SplitKernel : nil
        return Route(
            terms: termsSingleNAXKernel.prepare(
                template: [("T", DType.bfloat16), ("TC", rows)],
                grid: (256, 8, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8, 288], [8, 2048], [rows, 16]],
                outputDTypes: [.float32, .float16, .float32]),
            scan: scanNAXFP4TGKernel.prepare(
                template: [("TC", rows), ("N_TILE", tileN), ("LIMIT", limit)],
                grid: (128, 1, pc), threadGroup: (128, 1, 1),
                outputShapes: [[limTiles, rows], [pc, rows]],
                outputDTypes: [.uint16, .uint32]),
            top: nil,
            seeds: seedV3Kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("PART_COUNT", pc)],
                grid: (256, 1, rows), threadGroup: (256, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32]),
            rescue: (rescueSplit ?? rescueV3Kernel).prepare(
                template: [("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit)],
                grid: (32, rescueSplit == nil ? 1 : 4, (limit + 127) / 128),
                threadGroup: (32, rescueSplit == nil ? 1 : 4, 1),
                outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
            merge: mergeKernel.prepare(
                template: [("TC", rows)],
                grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]),
            nax: nax)
    }

    private static func makePair8(nax: NAXBank, limit: Int, tileN: Int?) -> Pair8 {
        let tn = tileN ?? 64
        let pc = (limit + tn - 1) / tn
        let limTiles = max(Self.tiles, pc * (tn / 4))
        let scanLaunch = tileN.map {
            scanNAXFP4TGKernel.prepare(
                template: [("TC", 8), ("N_TILE", $0), ("LIMIT", limit)],
                grid: (128, 1, pc), threadGroup: (128, 1, 1),
                outputShapes: [[limTiles, 8], [pc, 8]], outputDTypes: [.uint16, .uint32])
        } ?? scanPair8NAXFP4Kernel.prepare(
            template: [("T", DType.bfloat16), ("LIMIT", limit), ("N_ROWS", Self.n)],
            grid: (128, 1, pc), threadGroup: (128, 1, 1),
            outputShapes: [[limTiles, 8], [pc, 8]], outputDTypes: [.uint16, .uint32])
        return Pair8(
            nax: nax,
            terms: termsPair8NAXKernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (256, 8, 1), threadGroup: (256, 1, 1),
                outputShapes: [[8, 8, 288], [8, 2048], [8, 16]],
                outputDTypes: [.float32, .float16, .float32]),
            scan: scanLaunch,
            seeds: seedV3Kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit), ("PART_COUNT", pc)],
                grid: (256, 1, 8), threadGroup: (256, 1, 1),
                outputShapes: [[8]], outputDTypes: [.uint32]),
            rescue: rescueV3Kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", 8), ("LIMIT", limit)],
                grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
                outputShapes: [[41]], outputDTypes: [.uint32], initValue: 0),
            merge: mergePair8Kernel.prepare(
                grid: (8, 1, 1), threadGroup: (8, 1, 1),
                outputShapes: [[4], [4], [4], [4]],
                outputDTypes: [.int32, .int32, .int32, .int32]))
    }

    private static func qualifySingleNAX(
        rows: Int, limit: Int, nax: NAXBank, k2: Bool, preferredTileN: Int?,
        probes: [MLXArray], refCache: [Int: (tokens: MLXArray, nonFinite: MLXArray)],
        incumbent: Route, planes: MLXArray, sources: [MLXArray]
    ) -> (route: Route?, tileN: Int)? {
        let candidateTiles: [Int]
        if let explicit = Self.parseTileMode(Self.singleNaxMode) {
            candidateTiles = [explicit]
        } else if let pref = preferredTileN {
            candidateTiles = pref == 128 ? [128, 64] : [pref, 128]
        } else {
            candidateTiles = [128, 64, 256]
        }
        return try? withError { error -> (route: Route?, tileN: Int)? in
            func verify(_ cand: Route) throws -> Bool {
                for (i, x) in probes.enumerated() {
                    guard let ref = refCache[i] else { return false }
                    let out = cand.run(x, nil, sources)
                    guard out.count == 3 else { return false }
                    var checks = Self.checkTokens(out[0], out[1], ref: ref)
                    if i < 6 || (i >= 48 && i < 54) || i >= 96 {
                        let hint = Self.probeSeedHint(
                            probeIndex: i, rows: rows, limit: limit, referenceTokens: ref.tokens)
                        let s = cand.run(x, nil, sources, seedTokens: hint)
                        guard s.count == 3 else { return false }
                        checks.append(contentsOf: Self.checkTokens(s[0], s[1], ref: ref))
                    }
                    try error.check()
                    try checkedEval(checks)
                    guard checks.allSatisfy({ $0.item(Bool.self) }) else { return false }
                }
                return true
            }

            var bestNAX: Route? = nil
            var bestTileN = 128
            for tileN in candidateTiles {
                let cand = Self.routeSingleNAX(
                    rows: rows, limit: limit, nax: nax, tileN: tileN, k2: k2)
                try error.check()
                guard try verify(cand) else {
                    FileHandle.standardError.write(Data(
                        "[qwen4-plane-head] single nax fp4 tg\(tileN) rows=\(rows): MISMATCH\n".utf8))
                    continue
                }
                if let prev = bestNAX {
                    let better = try Qwen4ExpKernelChoice.preferAlternative(
                        "plane head single nax tg\(tileN) vs tg\(bestTileN) rows=\(rows)",
                        outputs: 2, trials: 16, cutoff: 0.99
                    ) { alt, i in
                        Array((alt ? cand : prev).run(probes[i], nil, sources).prefix(2))
                    }
                    try error.check()
                    if better { bestNAX = cand; bestTileN = tileN }
                } else {
                    bestNAX = cand; bestTileN = tileN
                }
            }
            guard let winner = bestNAX else { return nil }
            let chosen = try Self.singleNaxForced || Qwen4ExpKernelChoice.preferAlternative(
                "plane head single nax tg\(bestTileN) vs v3 rows=\(rows)",
                outputs: 2, trials: 16, cutoff: 0.99
            ) { alt, i in
                Array((alt ? winner.run(probes[i], nil, sources)
                    : incumbent.run(probes[i], planes, sources)).prefix(2))
            }
            try error.check()
            FileHandle.standardError.write(Data(
                "[qwen4-plane-head] single nax fp4 tg\(bestTileN) rows=\(rows): \(probes.count)/\(probes.count) probes ok, \(chosen ? "selected" : "kept v3")\n".utf8))
            return (chosen ? winner : nil, bestTileN)
        }
    }

    private static func preparePair8(
        nax: NAXBank, sources: [MLXArray], planes: MLXArray, route4: Route, limit: Int,
        full: @escaping (MLXArray) -> MLXArray
    ) -> Pair8? {
        let built: Pair8? = try? withError { error -> Pair8? in
            let probes8 = Self.probes(rows: 8, limit: limit, sources: sources)
            var pairs: [(MLXArray, MLXArray)] = []
            var refCache: [(tokens: MLXArray, nonFinite: MLXArray)] = []
            pairs.reserveCapacity(probes8.count)
            refCache.reserveCapacity(probes8.count)
            for x in probes8 {
                let pa = contiguous(x[0..., 0 ..< 4, 0...])
                let pb = contiguous(x[0..., 4 ..< 8, 0...])
                guard let ref = CBv2ParallelArgMax.pick(
                    full(x).reshaped([8, Self.n]), validVocab: limit)
                else { return nil }
                try error.check()
                try checkedEval(ref.tokens, ref.nonFinite)
                pairs.append((pa, pb))
                refCache.append(ref)
            }

            func verifyPair8(_ cand: Pair8, _ box: ErrorBox) throws -> Bool {
                for i in 0 ..< pairs.count {
                    let (pa, pb) = pairs[i]
                    let ref = refCache[i]
                    let out = cand.run(pa, pb, sources)
                    guard out.count == 5 else { return false }
                    var checks = Self.checkTokens(
                        concatenated([out[0], out[2]], axis: 0),
                        concatenated([out[1], out[3]], axis: 0), ref: ref)
                    if i < 6 || (i >= 48 && i < 54) || i >= 96 {
                        let hint = Self.probeSeedHint(
                            probeIndex: i, rows: 8, limit: limit, referenceTokens: ref.tokens)
                        let s = cand.run(pa, pb, sources, seedTokens: hint)
                        guard s.count == 5 else { return false }
                        checks.append(contentsOf: Self.checkTokens(
                            concatenated([s[0], s[2]], axis: 0),
                            concatenated([s[1], s[3]], axis: 0), ref: ref))
                    }
                    try box.check()
                    try checkedEval(checks)
                    guard checks.allSatisfy({ $0.item(Bool.self) }) else { return false }
                }
                return true
            }

            var bestPair8: Pair8? = nil
            var bestTag = "coop64"
            let stock = Self.makePair8(nax: nax, limit: limit, tileN: nil)
            try error.check()
            if try verifyPair8(stock, error) { bestPair8 = stock }

            if Self.pair8OptEnabled {
                let explicit = Self.parseTileMode(Self.pair8OptMode)
                let optTiles = explicit.map { [$0] } ?? [128, 64, 256]
                let optRes: (Pair8, String)? = try? withError { optErr -> (Pair8, String)? in
                    var cur = bestPair8
                    var curTag = bestTag
                    for tileN in optTiles {
                        let cand = Self.makePair8(nax: nax, limit: limit, tileN: tileN)
                        try optErr.check()
                        guard try verifyPair8(cand, optErr) else {
                            FileHandle.standardError.write(Data(
                                "[qwen4-plane-head-pair8] nax fp4 tg\(tileN): probe MISMATCH\n".utf8))
                            continue
                        }
                        if let prev = cur {
                            let take = try explicit != nil || Qwen4ExpKernelChoice.preferAlternative(
                                "plane head pair8 nax tg\(tileN) vs \(curTag)",
                                outputs: 4, trials: 16, cutoff: 0.99
                            ) { alt, i in
                                let (pa, pb) = pairs[i % 3]
                                return Array((alt ? cand : prev).run(pa, pb, sources).prefix(4))
                            }
                            try optErr.check()
                            if take { cur = cand; curTag = "tg\(tileN)" }
                        } else {
                            cur = cand; curTag = "tg\(tileN)"
                        }
                    }
                    return cur.map { ($0, curTag) }
                }
                if let (optCand, optTag) = optRes { bestPair8 = optCand; bestTag = optTag }
            }

            guard let cand = bestPair8 else { return nil }
            let faster = try Self.mode == "force" || Qwen4ExpKernelChoice.preferAlternative(
                "plane head pair8 nax vs 2x4", outputs: 4
            ) { alt, i in
                let (pa, pb) = pairs[i % 3]
                if alt { return Array(cand.run(pa, pb, sources).prefix(4)) }
                let ra = route4.run(pa, planes, sources)
                let rb = route4.run(pb, planes, sources)
                guard ra.count == 3, rb.count == 3 else { return [] }
                return [ra[0], ra[1], rb[0], rb[1]]
            }
            try error.check()
            FileHandle.standardError.write(Data(
                "[qwen4-plane-head-pair8] nax fp4 (\(bestTag)): \(probes8.count)/\(probes8.count) probes ok, selected=\(faster ? "yes" : "no")\n".utf8))
            return faster ? cand : nil
        }
        if built == nil {
            FileHandle.standardError.write(Data("[qwen4-plane-head-pair8] nax fp4: off\n".utf8))
        }
        return built
    }

    private static let fp4QuantHelper = """
        inline uint fp4_quant_code(float v, thread float& qval) {
            const uint sign = v < 0.0f ? 8u : 0u;
            const float a = metal::abs(v);
            uint c;
            if (a < 0.25f)      { c = 0u; qval = 0.0f; }
            else if (a < 0.75f) { c = 1u; qval = 0.5f; }
            else if (a < 1.25f) { c = 2u; qval = 1.0f; }
            else if (a < 1.75f) { c = 3u; qval = 1.5f; }
            else if (a < 2.5f)  { c = 4u; qval = 2.0f; }
            else if (a < 3.5f)  { c = 5u; qval = 3.0f; }
            else if (a < 5.0f)  { c = 6u; qval = 4.0f; }
            else                { c = 7u; qval = 6.0f; }
            if (sign) qval = -qval;
            return sign | c;
        }
        """

    private static let naxScanHelpers = """
        inline uint plane_nax_score_tile4(
            float4 acc4, float4 rs4, const device half* bounds,
            float4 m0, float4 m1, float norm_t, bool norm_ok,
            uint base_row, uint limit, thread ushort& out_limit
        ) {
            uint km = 0u, sm = 0u;
            _Pragma("clang loop unroll(full)")
            for (uint r = 0u; r < 4u; ++r) {
                if (base_row + r < limit) {
                    const float rs = rs4[r];
                    const float val_hat = acc4[r] * rs;
                    if (norm_ok && isfinite(rs) && isfinite(val_hat)) {
                        const device half4* bd4 = (const device half4*)(bounds + (base_row + r) * 8u);
                        const float err = 0x1p-19f + dot(float4(bd4[0]), m0) + dot(float4(bd4[1]), m1);
                        km = metal::max(km, plane_key(bfloat((val_hat + err) * norm_t)));
                        sm = metal::max(sm, plane_key(bfloat(val_hat * norm_t)));
                    } else {
                        km = 0xffffu;
                    }
                }
            }
            out_limit = ushort(km);
            return sm;
        }
        """

    private static let headerPair8NAX =
        "#include <metal_tensor>\n"
        + "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        + headerV3
        + "using namespace mpp::tensor_ops;\n"

    private static let headerNAXTG = headerPair8NAX + naxScanHelpers + "\n"

    private static let packNAXFP4Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack_nax_fp4",
        inputNames: ["w", "scales", "biases"],
        outputNames: ["w_out", "row_scale", "bounds"],
        source: packNAXFP4Source,
        header: headerV3 + fp4QuantHelper + "\n",
        ensureRowContiguous: true)

    private static let termsSingleNAXKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms_single_nax",
        inputNames: ["x"],
        outputNames: ["terms", "scan_x", "meta"],
        source: makeTermsNAXSource(paired: false),
        header: headerV3,
        ensureRowContiguous: true)

    private static let termsPair8NAXKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_terms_pair8_nax",
        inputNames: ["a", "b"],
        outputNames: ["terms", "scan_x", "meta"],
        source: makeTermsNAXSource(paired: true),
        header: headerV3,
        ensureRowContiguous: true)

    private static let scanNAXFP4TGKernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan_nax_fp4_tg",
        inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
        outputNames: ["limits", "part_best"],
        source: scanNAXFP4TGSource,
        header: headerNAXTG,
        ensureRowContiguous: true)

    private static let scanPair8NAXFP4Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan_pair8_nax_fp4",
        inputNames: ["scan_x", "meta", "w_nax", "row_scale", "bounds"],
        outputNames: ["limits", "part_best"],
        source: scanPair8NAXFP4Source,
        header: headerPair8NAX,
        ensureRowContiguous: true)

    private static let mergePair8Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_merge_pair8",
        inputNames: ["state"],
        outputNames: ["tokens_a", "flags_a", "tokens_b", "flags_b"],
        source: mergePair8Source,
        ensureRowContiguous: true)

    private static let packNAXFP4Source = """
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint row = threadgroup_position_in_grid.z;
        threadgroup float tg_m[8], tg_wc[8], tg_cc[8], tg_sc[1];
        const device ushort* src = (const device ushort*)w + row * 768u + block * 96u + lane * 3u;
        const ulong bits = ulong(src[0]) | (ulong(src[1]) << 16) | (ulong(src[2]) << 32);
        const uint g = block * 4u + (lane >> 3u);
        const uint idx = row * 32u + g;
        const float s_raw = float(scales[idx]);
        const float b_raw = float(biases[idx]);
        float wx[8];
        float lmax = 0.0f;
        for (uint i = 0; i < 8; ++i) {
          const uint q = uint(bits >> (6 * i)) & 63u;
          wx[i] = float(q) * s_raw + b_raw;
          lmax = metal::max(lmax, metal::abs(wx[i]));
        }
        lmax = simd_max(lmax);
        if (lane == 0u) tg_m[block] = lmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u && block == 0u) {
          float am = tg_m[0];
          for (uint k = 1; k < 8; ++k) am = metal::max(am, tg_m[k]);
          tg_sc[0] = (am * 0.72f) / 6.0f + 1.0e-12f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = tg_sc[0];
        for (int pass = 0; pass < 2; ++pass) {
          float wc = 0.0f, cc = 0.0f;
          const float inv_a = 1.0f / alpha;
          for (uint i = 0; i < 8; ++i) {
            float qv;
            fp4_quant_code(wx[i] * inv_a, qv);
            wc += wx[i] * qv;
            cc += qv * qv;
          }
          wc = simd_sum(wc);
          cc = simd_sum(cc);
          if (lane == 0u) { tg_wc[block] = wc; tg_cc[block] = cc; }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (lane == 0u && block == 0u) {
            float swc = 0.0f, scc = 0.0f;
            for (uint k = 0; k < 8; ++k) { swc += tg_wc[k]; scc += tg_cc[k]; }
            tg_sc[0] = (scc > 0.0f) ? (swc / scc) : 1.0e-12f;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          alpha = tg_sc[0];
        }
        const bool alpha_ok = isfinite(alpha) && alpha > 0.0f;
        const float inv_a = alpha_ok ? (1.0f / alpha) : 0.0f;
        float rest = alpha_ok ? 0.0f : INFINITY;
        float hi_sq = 0.0f, size = 0.0f;
        uint packed = 0u;
        for (uint i = 0; i < 8; ++i) {
          float qv;
          const uint c = fp4_quant_code(wx[i] * inv_a, qv);
          packed |= c << (4u * i);
          const float w_ap = qv * alpha;
          const float d = metal::abs(wx[i] - w_ap);
          rest += d * d;
          hi_sq += w_ap * w_ap;
          const float a = 63.0f * metal::abs(s_raw) + metal::abs(b_raw);
          size += a * a;
        }
        ((device uint*)(w_out + row * 1024u + block * 128u))[lane] = packed;
        if (lane == 0u && block == 0u) row_scale[row] = alpha;
        rest = simd_sum(rest);
        hi_sq = simd_sum(hi_sq);
        size = simd_sum(size);
        if (lane == 0u) {
          const float hnorm = metal::sqrt(hi_sq);
          const float bound = (metal::sqrt(rest) + hnorm * (0x1p-10f + 0x1p-19f)
              + metal::sqrt(size) * 0x1p-12f) * (1.0f + 0x1p-9f);
          bounds[row * 8u + block] = plane_half_up(bound);
        }
        """

    private static func makeTermsNAXSource(paired: Bool) -> String {
        let head = paired
            ? """
              const device T* xsrc = (t < 4u) ? a : b;
              const device T* v = xsrc + ((t & 3u) * 8u + block) * 256u + lane * 8u;
              """
            : """
              if (t >= uint(TC)) {
                hx[2u * lane] = half4(0.0h);
                hx[2u * lane + 1u] = half4(0.0h);
                return;
              }
              const device T* v = x + (t * 8u + block) * 256u + lane * 8u;
              """
        let okCond = paired ? "isfinite(norm) && norm < 1.0e15f" : "isfinite(norm) && norm < 1.0e15f && tot > 0.0f"
        let invExpr = paired ? "(ok && tot > 0.0f) ? (1.0f / sn) : 0.0f" : "ok ? (1.0f / sn) : 0.0f"
        return """
            const uint t = threadgroup_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup;
            const uint block = simdgroup_index_in_threadgroup;
            threadgroup float parts[8];
            threadgroup float tg_inv[1];
            device half4* hx = (device half4*)(scan_x + (t * 8u + block) * 256u);
            \(head)
            device float* p = terms + (t * 8u + block) * 288u;
            const float4 va = float4(v[0], v[1], v[2], v[3]);
            const float4 vb = float4(v[4], v[5], v[6], v[7]);
            ((device float4*)p)[2u * lane] = va;
            ((device float4*)p)[2u * lane + 1u] = vb;
            const float lsum = plane_lane_sum(v);
            p[256u + lane] = lsum;
            const float part = simd_sum(dot(va, va) + dot(vb, vb));
            if (lane == 0u) parts[block] = part;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && block == 0u) {
              float tot = parts[0];
              for (uint k = 1; k < 8; ++k) tot += parts[k];
              const float norm = metal::sqrt(tot) * (1.0f + 0x1p-10f);
              const bool ok = \(okCond);
              const float sn = ok ? metal::max(norm, 1.0e-15f) : INFINITY;
              const float inv = \(invExpr);
              tg_inv[0] = inv;
              for (uint k = 0; k < 8; ++k) {
                meta[t * 16u + k] = ok ? (metal::sqrt(metal::max(parts[k], 0.0f)) * inv + 1.0e-5f) : 1.0f;
              }
              meta[t * 16u + 8u] = sn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv = tg_inv[0];
            const bool has_inv = (inv != 0.0f);
            hx[2u * lane] = has_inv ? half4(va * inv) : half4(0.0h);
            hx[2u * lane + 1u] = has_inv ? half4(vb * inv) : half4(0.0h);
            """
    }

    private static let scanNAXFP4TGSource = """
        const uint tg = threadgroup_position_in_grid.z;
        const uint row0 = tg * uint(N_TILE);
        constexpr auto desc = matmul2d_descriptor(
            8, N_TILE, 2048, false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        tensor<device half, extents<int32_t, 2048, 8>, tensor_inline> X(
            const_cast<device half*>(scan_x), extents<int32_t, 2048, 8>());
        tensor<device metal_fp4_e2m1_format, extents<int32_t, 2048, N_TILE>, tensor_inline> mW(
            const_cast<device uchar*>(w_nax) + ulong(row0) * 1024ul,
            extents<int32_t, 2048, N_TILE>());
        threadgroup float tg_acc[8][N_TILE];
        tensor<threadgroup float, extents<int32_t, N_TILE, 8>, tensor_inline> Y(
            &tg_acc[0][0], extents<int32_t, N_TILE, 8>());
        op.run(X, mW, Y);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        if constexpr (N_TILE == 64) {
          const uint t = (TC == 8) ? (tid >> 4u) : sg;
          const uint lt = (TC == 8) ? (tid & 15u) : lane;
          uint best_w = 0u;
          if (t < uint(TC) && lt < 16u) {
            const uint tile = (row0 >> 2u) + lt;
            const uint base_row = row0 + lt * 4u;
            if (base_row < uint(LIMIT)) {
              const device float* mt = meta + t * 16u;
              ushort km = 0;
              const uint sm = plane_nax_score_tile4(
                  ((const threadgroup float4*)&tg_acc[t][0])[lt],
                  ((const device float4*)(row_scale + row0))[lt],
                  bounds, ((const device float4*)mt)[0], ((const device float4*)mt)[1],
                  mt[8u], isfinite(mt[8u]), base_row, uint(LIMIT), km);
              limits[tile * uint(TC) + t] = km;
              best_w = (sm << 16) | (65535u - tile);
            } else {
              limits[tile * uint(TC) + t] = 0;
            }
          }
          if constexpr (TC == 8) {
            best_w = metal::max(best_w, simd_shuffle_xor(best_w, 8));
            best_w = metal::max(best_w, simd_shuffle_xor(best_w, 4));
            best_w = metal::max(best_w, simd_shuffle_xor(best_w, 2));
            best_w = metal::max(best_w, simd_shuffle_xor(best_w, 1));
            if (lt == 0u) part_best[tg * 8u + t] = best_w;
          } else if (sg < uint(TC)) {
            best_w = simd_max(best_w);
            if (lane == 0u) part_best[tg * uint(TC) + t] = best_w;
          }
        } else {
          constexpr uint REPS = uint(N_TILE) / 128u;
          constexpr uint PASSES = (TC > 4) ? 2u : 1u;
          for (uint p = 0u; p < PASSES; ++p) {
            const uint t = sg + p * 4u;
            if (t >= uint(TC)) break;
            const device float* mt = meta + t * 16u;
            const float4 m0 = ((const device float4*)mt)[0];
            const float4 m1 = ((const device float4*)mt)[1];
            const float norm_t = mt[8u];
            const bool norm_ok = isfinite(norm_t);
            uint best_w = 0u;
            for (uint rep = 0u; rep < REPS; ++rep) {
              const uint lt = rep * 32u + lane;
              const uint tile = (row0 >> 2u) + lt;
              const uint base_row = row0 + lt * 4u;
              if (base_row < uint(LIMIT)) {
                ushort km = 0;
                const uint sm = plane_nax_score_tile4(
                    ((const threadgroup float4*)&tg_acc[t][0])[lt],
                    ((const device float4*)(row_scale + row0))[lt],
                    bounds, m0, m1, norm_t, norm_ok, base_row, uint(LIMIT), km);
                limits[tile * uint(TC) + t] = km;
                best_w = metal::max(best_w, (sm << 16) | (65535u - tile));
              } else {
                limits[tile * uint(TC) + t] = 0;
              }
            }
            best_w = simd_max(best_w);
            if (lane == 0u) part_best[tg * uint(TC) + t] = best_w;
          }
        }
        """

    private static let scanPair8NAXFP4Source = """
        const uint tg = threadgroup_position_in_grid.z;
        const uint row0 = tg * 64u;
        constexpr auto desc = matmul2d_descriptor(
            8, 64, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> X(
            const_cast<device half*>(scan_x), dextents<int32_t, 2>(2048, 8));
        typedef extents<int32_t, 2048, dynamic_extent> wext;
        tensor<device metal_fp4_e2m1_format, wext, tensor_inline> W(
            const_cast<device uchar*>(w_nax), wext(N_ROWS));
        auto mW = W.slice(0, int(row0));
        auto acc = op.template get_destination_cooperative_tensor<decltype(X), decltype(mW), float>();
        op.run(X, mW, acc);
        threadgroup ushort tg_key[8][64];
        threadgroup ushort tg_seed[8][64];
        const uint tid = thread_position_in_threadgroup.x;
        for (uint z = tid; z < 512u; z += 128u) {
          tg_key[z >> 6u][z & 63u] = 0u;
          tg_seed[z >> 6u][z & 63u] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const uint n = uint(idx[0]);
            const uint m = uint(idx[1]);
            if (m < 8u && (row0 + n) < uint(LIMIT)) {
              const float rs = row_scale[row0 + n];
              const float val_hat = acc[i] * rs;
              const device float* mt = meta + m * 16u;
              const float norm_t = mt[8u];
              uint kr = 0u, sr = 0u;
              if (isfinite(norm_t) && isfinite(rs) && isfinite(val_hat)) {
                const device half* bd = bounds + (row0 + n) * 8u;
                float err = 0x1p-19f;
                _Pragma("clang loop unroll(full)")
                for (uint bb = 0; bb < 8; ++bb) err += float(bd[bb]) * mt[bb];
                kr = plane_key(bfloat((val_hat + err) * norm_t));
                sr = plane_key(bfloat(val_hat * norm_t));
              } else {
                kr = 0xffffu;
              }
              tg_key[m][n] = ushort(kr);
              tg_seed[m][n] = ushort(sr);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
          const uint t = tid >> 4u;
          const uint lt = tid & 15u;
          const uint tile = (row0 >> 2u) + lt;
          if (tile * 4u < uint(LIMIT)) {
            const uint base_n = lt * 4u;
            ushort k0 = metal::max(tg_key[t][base_n], tg_key[t][base_n + 1u]);
            ushort k1 = metal::max(tg_key[t][base_n + 2u], tg_key[t][base_n + 3u]);
            limits[tile * 8u + t] = metal::max(k0, k1);
          } else {
            limits[tile * 8u + t] = 0;
          }
        }
        if (tid < 8u) {
          const uint t = tid;
          uint best_w = 0u;
          for (uint lt = 0; lt < 16u; ++lt) {
            const uint tile = (row0 >> 2u) + lt;
            if (tile * 4u < uint(LIMIT)) {
              const uint base_n = lt * 4u;
              uint s0 = metal::max(uint(tg_seed[t][base_n]), uint(tg_seed[t][base_n + 1u]));
              uint s1 = metal::max(uint(tg_seed[t][base_n + 2u]), uint(tg_seed[t][base_n + 3u]));
              uint sm = metal::max(s0, s1);
              best_w = metal::max(best_w, (sm << 16) | (65535u - tile));
            }
          }
          part_best[tg * 8u + t] = best_w;
        }
        """

    private static let mergePair8Source = """
        const uint t = thread_position_in_grid.x;
        uint best = 0, id = 0;
        for (uint s = 0; s < 4; ++s) {
          const uint word = state[t * 4 + s];
          if ((word >> 16) > best) {
            best = word >> 16;
            id = s * 65536u + (65535u - (word & 65535u));
          }
        }
        if (t < 4u) {
          tokens_a[t] = int(id);
          flags_a[t] = int(state[32u + t]);
        } else {
          tokens_b[t - 4u] = int(id);
          flags_b[t - 4u] = int(state[32u + t]);
        }
        """
}
