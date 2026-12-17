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
    /// Survivor tiles (of 62,020) above which a 4-bit round counts as wasted.
    static let busyTiles = 9_000
    /// Individual surviving rows (of 248,044) above which a 3-bit round falls
    /// back to V3 4-bit (`DARKBLOOM_QWEN4_PLANE_HEAD_3BIT_ROW_LIMIT`, default 12,000).
    static let busyRows3: Int = {
        guard let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_3BIT_ROW_LIMIT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let count = Int(raw), count >= 1_000
        else { return 12_000 }
        return count
    }()
    /// Rounds to stay on 4-bit after a flat 3-bit round before re-probing 3-bit.
    static let cooldown3Rounds = 16
    /// Explicit bit pin when `DARKBLOOM_QWEN4_PLANE_HEAD_BITS` is set (`3` or `4`).
    static let explicitBits: Int? = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_BITS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if raw == "3" { return 3 }
        if raw == "4" { return 4 }
        return nil
    }()
    /// Upper bits for single-bank fallback (`3` or `4`).
    static let bits: Int = explicitBits ?? 4
    /// Dual-bank adaptive 3-bit row-rescue + V3 4-bit (`DARKBLOOM_QWEN4_PLANE_HEAD_ADAPTIVE=0` disables).
    static let adaptiveEnabled: Bool = {
        guard explicitBits == nil else { return false }
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_ADAPTIVE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// Seed 3-bit rescue bar with 1-row draft token (`DARKBLOOM_QWEN4_PLANE_HEAD_3BIT_DRAFT_SEED=0` disables).
    static let draftSeed3Enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_3BIT_DRAFT_SEED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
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
    /// Tiles one SIMD group of the 3-bit rescue looks at (legacy constant).
    static let rescueSpan3 = 16

    private static let mode: String =
        (Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    static let enabled = !["0", "false", "off", "no"].contains(mode)
    private static let logRounds: Bool =
        Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLANE_HEAD_LOG"] == "1"

    private struct Route {
        let rows: Int
        let uses3BitRowRescue: Bool
        let terms: MLXFast.MLXFastKernel.Launch
        let scan: MLXFast.MLXFastKernel.Launch
        let top: MLXFast.MLXFastKernel.Launch?
        let seeds: MLXFast.MLXFastKernel.Launch
        let rescue: MLXFast.MLXFastKernel.Launch
        let merge: MLXFast.MLXFastKernel.Launch
        let emptyDrafts: MLXArray?

        /// `[tokens, flags, state]`, or empty when a launch is unavailable.
        func run(
            _ x: MLXArray, _ planes: MLXArray, _ sources: [MLXArray], drafts: MLXArray? = nil
        ) -> [MLXArray] {
            let prepared = terms([x])
            if uses3BitRowRescue {
                let draftInput: MLXArray
                if Qwen4ExpPlaneHead.draftSeed3Enabled, let drafts,
                    drafts.shape == [rows], drafts.dtype == .int32
                {
                    draftInput = drafts
                } else if let empty = emptyDrafts {
                    draftInput = empty
                } else {
                    return []
                }
                guard prepared.count == 4, sources.count == 3,
                    case let scanned = scan([prepared[1], prepared[2], prepared[3], planes]),
                    scanned.count == 2,
                    let bar = seeds([
                        prepared[0], scanned[1], draftInput, sources[0], sources[1], sources[2],
                    ]).first,
                    let state = rescue([
                        prepared[0], scanned[0], bar, sources[0], sources[1], sources[2],
                    ]).first
                else { return [] }
                let out = merge([state])
                return out.count == 2 ? [out[0], out[1], state] : []
            }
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
            guard prepared.count == 4, sources.count == 3,
                case let scanned = scan([prepared[1], prepared[2], prepared[3], planes]),
                scanned.count == 2,
                let bar = seeds([prepared[0], scanned[1], sources[0], sources[1], sources[2]]).first,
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
        let planes4: MLXArray?
        let planes3: MLXArray?
        let limit: Int
        let routes4: [Int: Route]
        let routes3: [Int: Route]
    }

    private enum BankChoice {
        case bit3
        case bit4
    }

    private let lock = NSLock()
    private var checked: Bank?
    /// The scan state of the last call, read once it is available.
    private var last: (state: MLXArray, rows: Int, used3Bit: Bool)?
    private var busy = 0
    private var pause = 0
    private var mode3Cooldown = 0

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
    func pick(_ linear: Linear?, x: MLXArray, limit: Int, tokens: MLXArray? = nil)
        -> (tokens: MLXArray, nonFinite: MLXArray)?
    {
        guard let head = linear as? QuantizedLinear, let biases = head.biases,
            x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048, x.dtype == .bfloat16,
            let bank = lock.withLock({ checked }), bank.limit == limit,
            bank.stream == .default,
            Self.identities([head.weight, head.scales, biases]) == bank.identities
        else { return nil }
        let rows = x.dim(1)
        let route3 = bank.planes3 != nil ? bank.routes3[rows] : nil
        let route4 = bank.planes4 != nil ? bank.routes4[rows] : nil
        guard route3 != nil || route4 != nil,
            let choice = admitted(has3Bit: route3 != nil, has4Bit: route4 != nil)
        else { return nil }
        let out: [MLXArray]
        let used3Bit: Bool
        switch choice {
        case .bit3:
            guard let route3, let planes3 = bank.planes3 else { return nil }
            let drafts: MLXArray?
            if Self.draftSeed3Enabled, let tokens,
                tokens.ndim == 2, tokens.dim(0) == 1, tokens.dim(1) == rows, rows >= 2
            {
                drafts = concatenated(
                    [tokens[0, 1...].asType(.int32), MLXArray([Int32(-1)])], axis: 0)
            } else {
                drafts = nil
            }
            out = route3.run(x, planes3, bank.sources, drafts: drafts)
            used3Bit = true
        case .bit4:
            guard let route4, let planes4 = bank.planes4 else { return nil }
            out = route4.run(x, planes4, bank.sources)
            used3Bit = false
        }
        guard out.count == 3 else { return nil }
        lock.withLock { last = (out[2], rows, used3Bit) }
        return (out[0], out[1])
    }

    /// Looks at the last round's survivor count without waiting for it.
    /// In adaptive mode, a flat 3-bit round immediately hands the next 16
    /// rounds to V3 4-bit; three busy rounds in a row give 32 rounds to the
    /// full head. Both banks are exact, so switching never alters tokens.
    private func admitted(has3Bit: Bool, has4Bit: Bool) -> BankChoice? {
        lock.withLock {
            if let (state, rows, used3Bit) = last {
                var ready = false
                if _mlx_array_is_available(&ready, state.ctx) == 0, ready {
                    last = nil
                    let count = Int(state.asArray(UInt32.self)[5 * rows])
                    if Self.logRounds {
                        let unit = used3Bit ? "rows (3-bit)" : "tiles (4-bit)"
                        FileHandle.standardError.write(
                            Data("[qwen4-plane-head] rows=\(rows) survivor \(unit)=\(count)\n".utf8))
                    }
                    if used3Bit {
                        if count > Self.busyRows3 {
                            if has4Bit {
                                mode3Cooldown = Self.cooldown3Rounds
                                busy = 0
                            } else {
                                busy += 1
                                if busy >= 3 {
                                    busy = 0
                                    pause = 32
                                }
                            }
                        } else {
                            busy = 0
                        }
                    } else {
                        busy = count > Self.busyTiles ? busy + 1 : 0
                        if busy >= 3 {
                            busy = 0
                            pause = 32
                        }
                        if mode3Cooldown > 0 { mode3Cooldown -= 1 }
                    }
                }
            }
            guard pause == 0 else {
                pause -= 1
                return nil
            }
            if has3Bit && mode3Cooldown == 0 { return .bit3 }
            if has4Bit { return .bit4 }
            return has3Bit ? .bit3 : nil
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
        let build4 = Self.adaptiveEnabled || Self.bits == 4
        let build3 = Self.adaptiveEnabled || Self.bits == 3
        let v3 = build4 && Self.v3Enabled
        let bank: Bank? = try? withError { error -> Bank? in
            var planes4: MLXArray? = nil
            var planes3: MLXArray? = nil
            var toEval: [MLXArray] = []
            if build4 {
                let packKernel = v3 ? Self.packV3 : Self.pack
                let stride = v3 ? Self.upperStride : Self.upperStride + Self.lowerStride
                guard let p4 = packKernel(
                    sources, grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
                    outputShapes: [[Self.tiles * stride]],
                    outputDTypes: [.uint32]
                ).first else { return nil }
                planes4 = p4
                toEval.append(p4)
            }
            if build3 {
                // Upper 3-bit plane ONLY (226.3 MB): exact individual-row rescue
                // reads the checkpoint's 6-bit weights directly from `sources`.
                guard let p3 = Self.pack3(
                    sources, grid: (32, 8, Self.tiles), threadGroup: (32, 8, 1),
                    outputShapes: [[Self.tiles * Self.upperStride3]],
                    outputDTypes: [.uint32]
                ).first else { return nil }
                planes3 = p3
                toEval.append(p3)
            }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(toEval)

            var routes4: [Int: Route] = [:]
            var routes3: [Int: Route] = [:]
            for rows in 2 ... 4 {
                let probes = Self.probes(rows: rows, limit: limit, sources: sources, peakedFor3Bit: false)
                // 1. Verify and time V3 (or legacy) 4-bit route vs full head.
                if let planes4 {
                    let route = v3
                        ? Self.routeV3(rows: rows, limit: limit)
                        : Self.route(rows: rows, limit: limit)
                    try error.check()
                    var same = true
                    for x in probes {
                        let out = route.run(x, planes4, sources)
                        guard out.count == 3,
                            let reference = CBv2ParallelArgMax.pick(
                                full(x).reshaped([rows, Self.n]), validVocab: limit)
                        else {
                            same = false
                            break
                        }
                        let flags = all(out[1] .== reference.nonFinite)
                        let tokens = all((out[0] .== reference.tokens) .|| (reference.nonFinite .!= 0))
                        try error.check()
                        try checkedEval(flags, tokens)
                        guard flags.item(Bool.self), tokens.item(Bool.self) else {
                            same = false
                            break
                        }
                    }
                    if same {
                        let label = v3 ? "plane head v3 rows=\(rows)" : "plane head rows=\(rows)"
                        let faster = try Self.mode == "force" || Qwen4ExpKernelChoice.preferAlternative(
                            label, outputs: 2
                        ) { alternative, i in
                            let x = probes[i]
                            if alternative { return Array(route.run(x, planes4, sources).prefix(2)) }
                            guard let picked = CBv2ParallelArgMax.pick(
                                full(x).reshaped([rows, Self.n]), validVocab: limit)
                            else { return [] }
                            return [picked.tokens, picked.nonFinite]
                        }
                        try error.check()
                        if faster { routes4[rows] = route }
                    }
                }
                // 2. Verify and time 3-bit individual-row rescue route against V3 4-bit
                //    (or full head when 4-bit was not built/selected).
                if let planes3 {
                    let route = Self.route3(rows: rows, limit: limit)
                    try error.check()
                    let probes3 = Self.probes(rows: rows, limit: limit, sources: sources, peakedFor3Bit: true)
                    var same = true
                    for (probeIdx, x) in probes3.enumerated() {
                        let seedDrafts: MLXArray? =
                            Self.draftSeed3Enabled && probeIdx % 2 == 0
                            ? MLXArray((0 ..< rows).map {
                                $0 == rows - 1
                                    ? Int32(-1)
                                    : Int32((probeIdx * 7_919 + $0 * 60_013 + 11) % limit)
                            })
                            : nil
                        let out = route.run(x, planes3, sources, drafts: seedDrafts)
                        guard out.count == 3,
                            let reference = CBv2ParallelArgMax.pick(
                                full(x).reshaped([rows, Self.n]), validVocab: limit)
                        else {
                            same = false
                            break
                        }
                        let flags = all(out[1] .== reference.nonFinite)
                        let tokens = all((out[0] .== reference.tokens) .|| (reference.nonFinite .!= 0))
                        try error.check()
                        try checkedEval(flags, tokens)
                        guard flags.item(Bool.self), tokens.item(Bool.self) else {
                            same = false
                            break
                        }
                    }
                    if same {
                        let timedDrafts: [MLXArray] = (0 ..< 3).map { i in
                            MLXArray((0 ..< rows).map {
                                $0 == rows - 1
                                    ? Int32(-1)
                                    : Int32((i * 7_919 + $0 * 60_013 + 11) % limit)
                            })
                        }
                        eval(timedDrafts)
                        let faster: Bool
                        if Self.mode == "force" {
                            faster = true
                        } else if let r4 = routes4[rows], let p4 = planes4 {
                            faster = try Qwen4ExpKernelChoice.preferAlternative(
                                "plane head 3 bits row-rescue vs \(v3 ? "v3 " : "")4 bits rows=\(rows)",
                                outputs: 2, trials: 24, cutoff: 0.985
                            ) { alternative, i in
                                let slot = i % 3
                                let x = probes3[slot]
                                if alternative {
                                    return Array(
                                        route.run(
                                            x, planes3, sources,
                                            drafts: timedDrafts[slot]
                                        ).prefix(2))
                                }
                                return Array(r4.run(x, p4, sources).prefix(2))
                            }
                        } else {
                            faster = try Qwen4ExpKernelChoice.preferAlternative(
                                "plane head 3 bits row-rescue rows=\(rows)",
                                outputs: 2, trials: 24, cutoff: 0.985
                            ) { alternative, i in
                                let slot = i % 3
                                let x = probes3[slot]
                                if alternative {
                                    return Array(
                                        route.run(
                                            x, planes3, sources,
                                            drafts: timedDrafts[slot]
                                        ).prefix(2))
                                }
                                guard let picked = CBv2ParallelArgMax.pick(
                                    full(x).reshaped([rows, Self.n]), validVocab: limit)
                                else { return [] }
                                return [picked.tokens, picked.nonFinite]
                            }
                        }
                        try error.check()
                        if faster { routes3[rows] = route }
                    }
                }
            }
            guard !routes4.isEmpty || !routes3.isEmpty else { return nil }
            return Bank(
                sources: sources, identities: ids, stream: .default,
                planes4: routes4.isEmpty ? nil : planes4,
                planes3: routes3.isEmpty ? nil : planes3,
                limit: limit, routes4: routes4, routes3: routes3)
        }
        lock.withLock {
            checked = bank
            last = nil
            busy = 0
            pause = 0
            mode3Cooldown = 0
        }
        let tag4 = v3 ? "v3 4-bit" : "4-bit"
        FileHandle.standardError.write(
            Data(
                "[qwen4-plane-head] \(tag4) widths \(bank?.routes4.keys.sorted() ?? []), v3 3-bit row-rescue widths \(bank?.routes3.keys.sorted() ?? [])\n"
                    .utf8))
    }

    private static func route(rows: Int, limit: Int) -> Route {
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("TILES", tiles),
        ]
        return Route(
            rows: rows,
            uses3BitRowRescue: false,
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
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]),
            emptyDrafts: nil)
    }

    private static func routeV3(rows: Int, limit: Int) -> Route {
        let partCount = (limit + 15) / 16
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("PART_COUNT", partCount),
        ]
        return Route(
            rows: rows,
            uses3BitRowRescue: false,
            terms: termsV3Kernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8, 288], [rows, 8, 256], [rows, 8, 32], [rows, 16]],
                outputDTypes: [.float32, .float16, .float32, .float32]),
            scan: scanV3Kernel.prepare(
                template: shape, grid: (32, 4, partCount), threadGroup: (32, 4, 1),
                outputShapes: [[partCount * 4, rows], [partCount, rows]],
                outputDTypes: [.uint16, .uint32]),
            top: nil,
            seeds: seedV3Kernel.prepare(
                template: shape, grid: (256, 1, rows), threadGroup: (256, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32]),
            rescue: rescueV3Kernel.prepare(
                template: [("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit)],
                grid: (32, 1, (limit + 127) / 128), threadGroup: (32, 1, 1),
                outputShapes: [[5 * rows + 1]], outputDTypes: [.uint32], initValue: 0),
            merge: mergeKernel.prepare(
                template: [("TC", rows)],
                grid: (rows, 1, 1), threadGroup: (rows, 1, 1),
                outputShapes: [[rows], [rows]], outputDTypes: [.int32, .int32]),
            emptyDrafts: nil)
    }

    private static func route3(rows: Int, limit: Int) -> Route {
        let partCount = (limit + 15) / 16
        let shape: [(String, any KernelTemplateArg)] = [
            ("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("PART_COUNT", partCount),
        ]
        let chunks = (limit + 15) / 16
        let groups = (chunks + 1) / 2
        let emptyDrafts = MLXArray([Int32](repeating: -1, count: rows))
        eval(emptyDrafts)
        return Route(
            rows: rows,
            uses3BitRowRescue: true,
            terms: termsV3Kernel.prepare(
                template: [("T", DType.bfloat16)],
                grid: (256, rows, 1), threadGroup: (256, 1, 1),
                outputShapes: [[rows, 8, 288], [rows, 8, 256], [rows, 8, 32], [rows, 16]],
                outputDTypes: [.float32, .float16, .float32, .float32]),
            scan: scanKernel3.prepare(
                template: shape, grid: (32, 4, partCount), threadGroup: (32, 4, 1),
                outputShapes: [[partCount * 16, rows], [partCount, rows]],
                outputDTypes: [.uint16, .uint32]),
            top: nil,
            seeds: seedKernel3.prepare(
                template: shape, grid: (256, 1, rows), threadGroup: (256, 1, 1),
                outputShapes: [[rows]], outputDTypes: [.uint32]),
            rescue: rescueKernel3.prepare(
                template: [("T", DType.bfloat16), ("TC", rows), ("LIMIT", limit), ("GROUPS", groups)],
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
    private static func probes(rows: Int, limit: Int, sources: [MLXArray], peakedFor3Bit: Bool)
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
            // The timed probes should leave about as many survivors as real text.
            let cosine =
                peakedFor3Bit && i < 3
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

    // MARK: V3 Three upper bits (226.3 MB upper-only + half4/8-block CS/qwen4_lane_sum + individual-row rescue).

    private static let header3 = headerV3 + "\n" + splitHeader
    private static let pack3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_pack_v3_3bit",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packSource3, header: header3, ensureRowContiguous: true)
    private static let scanKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_scan_v3_3bit",
        inputNames: ["scan_x", "sums_hat", "meta", "bank"], outputNames: ["limits", "part_best"],
        source: scanSource3, header: header3, ensureRowContiguous: true)
    private static let seedKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_seed_v3_3bit",
        inputNames: ["terms", "part_best", "drafts", "w", "scales", "biases"], outputNames: ["seeds"],
        source: seedSource3, header: header3, ensureRowContiguous: true)
    private static let rescueKernel3 = MLXFast.metalKernel(
        name: "qwen4_plane_head_rescue_v3_3bit",
        inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"], outputNames: ["state"],
        source: rescueSource3, header: header3, ensureRowContiguous: true, atomicOutputs: true)

    static let splitHeader = """
        inline uint4 plane_unpack3(const device uint* p) {
            const uint3 w = uint3(p[0], p[1], p[2]);
            return uint4(w, (w.x >> 24) | ((w.y >> 24) << 8) | ((w.z >> 24) << 16));
        }

        // Exact 6-bit dot product for ONE vocabulary row `id` (1,664 B contiguous
        // across the 32 lanes, vs 6,720 B for a 4-row tile).
        template <typename T, int TC>
        inline void plane_exact_row(
            const device uint* w, const device T* scales, const device T* biases,
            const device float* terms, uint id, uint open, uint lane,
            thread float (&result)[TC]) {
            const device ushort* row_w = (const device ushort*)w + id * 768u;
            const device T* row_s = scales + id * 32u;
            const device T* row_b = biases + id * 32u;
            for (uint k = 0; k < 8; ++k) {
                const device ushort* v = row_w + k * 96u + lane * 3u;
                const ulong bits = ulong(v[0]) | (ulong(v[1]) << 16) | (ulong(v[2]) << 32);
                const float s = float(row_s[k * 4u + lane / 8u]);
                const float b = float(row_b[k * 4u + lane / 8u]);
                float wf[12];
                plane_fragments_raw(bits, wf);
                for (int t = 0; t < TC; ++t) {
                    if ((open & (1u << t)) == 0u) continue;
                    const device float* p = terms + (uint(t) * 8u + k) * 288u;
                    float xt[8];
                    for (uint i = 0; i < 8; ++i) xt[i] = p[8u * lane + i];
                    plane_scale(xt);
                    result[t] += plane_dot(wf, xt, s, b, p[256u + lane]);
                }
            }
        }
        """

    // Upper-only 3-bit V3 tile (912 uint32 = 3,648 B = 226.3 MB total, -21.9% vs V3 4-bit):
    // [0..767] 3-bit codes, [768..895] pre-scaled half2(8*s, b+3.5*s),
    // [896..911] 8 x half4 per-block Cauchy-Schwarz bounds (zero extra bytes).
    static let packSource3 = """
        const uint lane = thread_position_in_threadgroup.x;
        const uint block = thread_position_in_threadgroup.y;
        const uint tile = threadgroup_position_in_grid.z;
        device uint* upper = bank + tile * 912u;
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
          const half h_s8 = half(8.0f * s_raw);
          const half h_mid = half(b_raw + 3.5f * s_raw);
          const float s8_h = float(h_s8);
          const float mid_h = float(h_mid);
          if (!isfinite(h_s8) || !isfinite(h_mid)) { rest[r] = INFINITY; }
          for (uint i = 0; i < 8; ++i) {
            const uint q = uint(bits >> (6 * i)) & 63u;
            const uint hi = q >> 3;
            high[r] |= hi << (3 * i);
            const float w_ex = float(q) * s_raw + b_raw;
            const float w_ap = float(hi) * s8_h + mid_h;
            const float d = metal::abs(w_ex - w_ap) + metal::abs(mid_h - b_raw) * 0.015625f;
            rest[r] += d * d;
            const float wh = metal::abs(float(hi) * s8_h);
            hi_sq[r] += wh * wh;
            const float a = 63.0f * metal::abs(s_raw) + metal::abs(b_raw);
            size[r] += a * a;
          }
        }
        // Rows 0...2 in the low 24 bits of three uints, row 3 in their top bytes.
        for (uint i = 0; i < 3; ++i) {
          upper[block * 96u + lane * 3u + i] = high[i] | (((high.w >> (8 * i)) & 255u) << 24);
        }
        if (lane < 16u) {
          const uint idx = (tile * 4u + lane % 4u) * 32u + block * 4u + lane / 4u;
          const float s = float(scales[idx]);
          const float b = float(biases[idx]);
          upper[768u + block * 16u + lane] =
              as_type<uint>(half2(half(8.0f * s), half(b + 3.5f * s)));
        }
        rest = simd_sum(rest);
        hi_sq = simd_sum(hi_sq);
        size = simd_sum(size);
        if (lane == 0u) {
          const float4 bound = (metal::sqrt(rest) + metal::sqrt(hi_sq) * 0x1p-11f
              + metal::sqrt(size) * 0x1p-14f) * (1.0f + 0x1p-9f);
          half4 hb;
          for (uint r = 0; r < 4; ++r) hb[r] = plane_half_up(bound[r]);
          ((device half4*)(upper + 896u))[block] = hb;
        }
        """

    // V3 3-bit scan: 4 SIMD groups, half4 scan_x, pre-scaled half2 factors,
    // 8-block half bounds, qwen4_lane_sum, per-row limits, fused part_best.
    static let scanSource3 = """
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tg = threadgroup_position_in_grid.z;
        const uint tile = tg * 4u + sg;
        threadgroup uint tg_words[TC][4];
        if (tile * 4u < uint(LIMIT)) {
          const device uint* upper = bank + tile * 912u;
          const device uint4* factors = (const device uint4*)(upper + 768u);
          float partial[TC][4];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            partial[t][0] = 0.0f; partial[t][1] = 0.0f;
            partial[t][2] = 0.0f; partial[t][3] = 0.0f;
          }
          for (uint k = 0; k < 8; ++k) {
            const uint4 codes = plane_unpack3(upper + k * 96u + lane * 3u);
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
              const uint c = codes[r];
              const float4 lo = float4((uint4(c) >> uint4(0u, 3u, 6u, 9u)) & 7u);
              const float4 hi = float4((uint4(c) >> uint4(12u, 15u, 18u, 21u)) & 7u);
              const half2 sm = as_type<half2>(f[r]);
              const float s8 = float(sm.x);
              const float mid = float(sm.y);
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                partial[t][r] += s8 * (dot(lo, float4(a[t])) + dot(hi, float4(b[t])))
                    + mid * sums[t];
              }
            }
          }
          const device half* reach_h = (const device half*)(upper + 896u);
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
          if (lane < uint(TC * 4)) {
            limits[(tile * 4u + r_me) * uint(TC) + t_me] = ushort(key_r);
          }
          seed_r = metal::max(seed_r, simd_shuffle_down(seed_r, 2));
          seed_r = metal::max(seed_r, simd_shuffle_down(seed_r, 1));
          if ((lane & 3u) == 0u && t_me < uint(TC)) {
            tg_words[t_me][sg] = (seed_r << 16) | (65535u - tile);
          }
        } else {
          if (lane < uint(TC * 4)) {
            limits[(tile * 4u + (lane & 3u)) * uint(TC) + (lane >> 2u)] = 0;
          }
          if (lane < uint(TC)) tg_words[lane][sg] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < uint(TC)) {
          part_best[tg * uint(TC) + lane] = metal::max(
              metal::max(tg_words[lane][0], tg_words[lane][1]),
              metal::max(tg_words[lane][2], tg_words[lane][3]));
        }
        """

    // V3 3-bit seed: reduces part_best + scores winner tile + 1-row draft token seed.
    static let seedSource3 = """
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
          float result[TC][4] = {};
          plane_exact_raw<T, TC>(w, scales, biases, terms, tile, 1u << t, lane, result);
          const float val = qwen4_lane_sum<4>(result[t], lane);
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
        const int draft_id = drafts[t];
        if (draft_id >= 0 && uint(draft_id) < uint(LIMIT) && (uint(draft_id) >> 2) != tile) {
          float dres[1] = {};
          plane_exact_row<T, 1>(
              w, scales, biases, terms + uint(t) * 8u * 288u, uint(draft_id), 1u, lane, dres);
          const T dval = T(simd_sum(dres[0]));
          if (lane == 0u && plane_finite(dval)) key = metal::max(key, plane_key(dval));
        }
        if (lane == 0u) seeds[t] = key;
        """

    // Individual vocabulary-row exact rescue: coalesced 16-row chunks (128 B
    // at TC=4) strided by GROUPS; only surviving rows are read (1,664 B/row).
    static let rescueSource3 = """
        const uint lane = thread_index_in_simdgroup;
        const uint first = threadgroup_position_in_grid.z;
        const uint chunk = first + (lane >> 4) * uint(GROUPS);
        const uint mine = chunk * 16u + (lane & 15u);
        uint wanted = 0u;
        if (mine < uint(LIMIT)) {
          for (int t = 0; t < TC; ++t) {
            if (uint(limits[mine * uint(TC) + uint(t)]) >= seeds[t]) wanted |= 1u << t;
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
          const uint id = (first + (at >> 4) * uint(GROUPS)) * 16u + (at & 15u);
          const uint open = simd_shuffle(wanted, ushort(at));
          float result[TC] = {};
          plane_exact_row<T, TC>(w, scales, biases, terms, id, open, lane, result);
          for (int t = 0; t < TC; ++t) {
            if ((open & (1u << t)) == 0u) continue;
            const T value = T(simd_sum(result[t]));
            if (lane != 0u) continue;
            if (!plane_finite(value)) {
              atomic_store_explicit(&state[TC * 4 + t], 1u, memory_order_relaxed);
              continue;
            }
            const uint key = plane_key(value);
            if (key < seeds[t]) continue;
            atomic_fetch_max_explicit(&state[t * 4 + int(id >> 16)],
                (key << 16) | (65535u - (id & 65535u)), memory_order_relaxed);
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
        inputNames: ["terms", "part_best", "w", "scales", "biases"], outputNames: ["seeds"],
        source: seedV3Source, header: headerV3, ensureRowContiguous: true)
    private static let rescueV3Kernel = MLXFast.metalKernel(
        name: "qwen4_plane_head_rescue_v3",
        inputNames: ["terms", "limits", "seeds", "w", "scales", "biases"], outputNames: ["state"],
        source: rescueV3Source, header: headerV3, ensureRowContiguous: true, atomicOutputs: true)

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
          float result[TC][4] = {};
          plane_exact_raw<T, TC>(w, scales, biases, terms, tile, 1u << t, lane, result);
          const float val = qwen4_lane_sum<4>(result[t], lane);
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
