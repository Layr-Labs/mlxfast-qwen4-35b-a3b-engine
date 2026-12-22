// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Zero-copy fused write + direct paged exact-vector SDPA + fused output gate
// for single-stream dense Qwen4 full-attention decode and MTP verify windows.
//
// Replaces the 6-launch chain (contiguous values copy, segment KV write,
// covering range gather, segment completion witness, contiguous sdpa_vector,
// and transpose + sigmoidGate) with ONE Metal launch that:
//   1. Performs the single-writer in-place K/V write of the window's L tokens
//      into the single KV segment (race-free: all threadgroups read the newest
//      L tokens from the input K/V tensors directly, never from the freshly
//      written segment slots, and chain `group.writeFence`).
//   2. Reads historical K/V directly from the paged segment using 128-bit
//      `uint4` loads and shift/mask page addressing (`i >> 4`, `i & 15`,
//      `page - bound0`), eliminating the whole-history gather copy and
//      temporary buffer allocation.
//   3. Preserves MLX's `sdpa_vector` one-pass arithmetic expression for
//      expression (`BN = 32` strided key striping, `fast::exp`, `simd_max`,
//      `simd_sum`, `precise::divide`, exact causal bound), while amortizing
//      K/V loads across `HPT = 2` query heads per threadgroup for `L >= 3`
//      and using a 4-bank reduction buffer to cut threadgroup barriers 4x.
//   4. Applies exact `Sigmoid` gating (`out * sigmoid(gate)`) directly in the
//      store epilogue, writing contiguous `[1, L, HQ * D]` output ready for
//      `o_proj`.
//
// Kill switch: `DARKBLOOM_QWEN4_DIRECT_PAGED_SDPA=0` (also `false/no/off`)
// restores the existing `qwen4AttendDense` + `sigmoidGate` path.
//
// Verify windows (2 to 4 rows) take `fastVerifyKernel` once a load-time
// self-check has matched it bit for bit against `verifyKernel`. Every score,
// running max, exponential, sum and output element is the same expression on
// the same operands in the same order. It reads the page table, the gate and
// the newest key before the key loop, issues the key/value loads of `UNR`
// keys before their scores, transposes the partial outputs through a padded
// threadgroup buffer (no bank conflicts) six values per barrier, and sums each
// output dimension over the 32 simdgroups with the butterfly `simd_sum`
// performs (xor 1, 2, 4, 8, 16), exchanged so that lane j < 8 finishes
// dimension j (one divide and gate per lane). Kill switch:
// `DARKBLOOM_QWEN4_QSA_SDPA_FAST=0`.
//
// Given the raw q/k projections (`Qwen4QKPrework`), the same launch also does
// the q/k norm and rope `qwen4_qsa_qk_norm_rope` would do for its own rows
// (that kernel's per-row code; a separate launch otherwise), and one
// threadgroup per kv head writes that head's window keys. Checked at load
// against `qwen4_qsa_qk_norm_rope` + `verifyKernel`. Kill switch:
// `DARKBLOOM_QWEN4_QSA_QK_PREWORK=0`.

import Foundation
import MLX
import MLXFast
import MLXRandom

/// `gate`, the output gate of the window whose attention is being built, made again so that its last launch comes right behind
/// given ones. Set only while that one graph is built, on the thread that builds it, and used for that very array.
public struct CBv2LateGate: @unchecked Sendable {
    @TaskLocal public static var current: CBv2LateGate?
    public struct PrefetchWeight: @unchecked Sendable {
        public let weight: MLXArray
        public init(_ weight: MLXArray) { self.weight = weight }
    }
    /// Optional 8.4 MB output-projection weight to stream into SLC on the 8 idle M5 Max GPU cores during 32-TG pair8 SDPA.
    @TaskLocal public static var prefetchWeight: PrefetchWeight?
    let gate: MLXArray
    let make: ([MLXArray]) -> MLXArray?
    public init(gate: MLXArray, make: @escaping ([MLXArray]) -> MLXArray?) {
        self.gate = gate
        self.make = make
    }
}

enum PagedDirectVectorSDPA {
    static let environmentKey = "DARKBLOOM_QWEN4_DIRECT_PAGED_SDPA"
    static let headDim = 256
    static let pageSize = 16
    static let maximumKeys = PagedCausalVectorVerify.maximumKeys

    static let enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabled }

    static let fastEnvironmentKey = "DARKBLOOM_QWEN4_QSA_SDPA_FAST"
    static let fastEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment[fastEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static let fastVerdictsKey = "DARKBLOOM_QWEN4_SDPA_16K_TGP"
    static let sdpa16KMode: String = {
        let raw = ProcessInfo.processInfo.environment[fastVerdictsKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        return raw == "force" ? "force" : "race"
    }()
    nonisolated(unsafe) private static var fast16KVerdicts: [DType: Bool] = [:]
    nonisolated(unsafe) private static var prework16KVerdicts: [DType: Bool] = [:]

    static func fast16KActive(_ dtype: DType) -> Bool {
        sdpa16KMode != "off" && cacheLock.withLock { fast16KVerdicts[dtype] == true }
    }

    static func prework16KActive(_ dtype: DType) -> Bool {
        sdpa16KMode != "off" && cacheLock.withLock { prework16KVerdicts[dtype] == true }
    }

    /// `DARKBLOOM_QWEN4_SDPA_W3_H1_U1=1` (default off): the fast verify launch at width 3 only
    /// runs one query head per threadgroup, one key batch per load (H1 U1, twice the groups)
    /// and finishes its eight output sums with one lane-sum butterfly. Each form (separate
    /// and fused q/k) serves after its own bit-exact check against the verify launch and a
    /// held load race against the selected fast launch (16K or not). Other widths, and every
    /// width when this is unset, keep the stock shape. No new buffers.
    static let w3H1U1Requested: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_W3_H1_U1"] == "1"
        && fastKernelSourceW3 != nil
    nonisolated(unsafe) private static var w3Verdicts: [String: Bool] = [:]

    static func w3Active(_ dtype: DType, prework: Bool) -> Bool {
        w3H1U1Requested && cacheLock.withLock { w3Verdicts["\(dtype)/\(prework)"] == true }
    }

    /// The self-check's verdict per dtype (nil: not checked in this process,
    /// and serving never checks on first use).
    nonisolated(unsafe) private static var fastVerdicts: [DType: Bool] = [:]

    static func fastActive(_ dtype: DType) -> Bool {
        fastEnabled && cacheLock.withLock { fastVerdicts[dtype] == true }
    }

    static let fastMaximumPages: Int32 = 1 << 18

    static let pair8EnvironmentKey = "DARKBLOOM_QWEN4_QSA_PAIR8_SDPA"
    static let pair8Enabled: Bool = {
        let raw = ProcessInfo.processInfo.environment[pair8EnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    nonisolated(unsafe) private static var pair8Verdicts: [DType: Bool] = [:]

    package static func pair8Active(_ dtype: DType) -> Bool {
        isEnabled && pair8Enabled && cacheLock.withLock { pair8Verdicts[dtype] == true }
    }

    static let pair8QKEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PAIR8_QK_FOLD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    nonisolated(unsafe) private static var pair8QKVerdicts: [DType: Bool] = [:]

    static func pair8QKActive(_ dtype: DType) -> Bool {
        pair8Active(dtype) && pair8QKEnabled && cacheLock.withLock { pair8QKVerdicts[dtype] == true }
    }

    /// `DARKBLOOM_QWEN4_SDPA_REGQ_NARROW=0` keeps the paired launch's queries in threadgroup memory.
    private static let pair8RegQEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_REGQ_NARROW"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    /// The served form of the paired launch: 0 threadgroup queries, else an index of `pair8RegQ`.
    nonisolated(unsafe) private static var pair8QKForm: [DType: Int] = [:]

    static func pair8QKFits(_ prework: Qwen4QKPrework, dtype: DType, width: Int = 8) -> Bool {
        prework.rotaryDim == 64
            && prework.rawQueries.shape == [1, width, 16, headDim] && prework.rawQueries.dtype == dtype
            && prework.rawKeys.shape == [1, width, 2, headDim] && prework.rawKeys.dtype == dtype
            && prework.queryNorm.shape == [headDim] && prework.keyNorm.shape == [headDim]
            && prework.queryNorm.dtype == dtype && prework.keyNorm.dtype == dtype
    }

    static let preworkEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_QSA_QK_PREWORK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "on", "yes"].contains(raw ?? "")
    }()
    nonisolated(unsafe) private static var preworkVerdicts: [DType: Bool] = [:]

    static func preworkActive(_ dtype: DType) -> Bool {
        preworkEnabled && cacheLock.withLock { preworkVerdicts[dtype] == true }
    }

    /// Whether `prework` describes this window's q/k projections in the
    /// layout the fused launch reads.
    static func preworkFits(
        _ prework: Qwen4QKPrework, queries: MLXArray, keys: MLXArray
    ) -> Bool {
        let q = prework.rawQueries
        let k = prework.rawKeys
        return prework.rotaryDim == 64 && q.ndim == 4 && k.ndim == 4
            && q.dim(0) == 1 && q.dim(1) == queries.dim(2) && q.dim(2) == queries.dim(1)
            && q.dim(3) == headDim && q.dtype == queries.dtype
            && k.dim(0) == 1 && k.dim(1) == keys.dim(2) && k.dim(2) == keys.dim(1)
            && k.dim(3) == headDim && k.dtype == queries.dtype
            && prework.queryNorm.ndim == 1 && prework.queryNorm.dim(0) == headDim
            && prework.keyNorm.ndim == 1 && prework.keyNorm.dim(0) == headDim
    }

    /// Query heads per threadgroup and keys per load batch of the fast launch.
    static func fastShape(width: Int) -> (hpt: Int, unr: Int) {
        width >= 3 ? (2, 2) : (1, 1)
    }

    /// Direct verify can use the current table for both reads and reserved
    /// writes, and publish the next RoPE offset alongside the write fence.
    private static let verifyPlanEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PAGED_VERIFY_PLAN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct LaunchKey: Hashable {
        let dtype: DType
        let kvH: Int
        let qH: Int
        let qL: Int
        let verifyPlan: Bool
        let fast: Bool
        let rotaryDim: Int
        var variant: Int = 0
    }

    private static let launchCacheLimit = 64
    private static let scalarCacheLimit = 32
    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var launchCache:
        [LaunchKey: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var scaleCache: [UInt32: MLXArray] = [:]
    nonisolated(unsafe) private static var vbaseCache: [Int: MLXArray] = [:]
    // The allocator can alternate segments between layers. Keep the latest
    // immutable four integers per segment base, never a row, table or fence.
    nonisolated(unsafe) private static var windows:
        [Int32: (frontier: Int, width: Int, meta: MLXArray)] = [:]

    private static func windowMeta(frontier: Int, width: Int, bound: Int32) -> MLXArray {
        cacheLock.withLock {
            let last = windows[bound]
            if let last, last.frontier == frontier, last.width == width {
                return last.meta
            }
            let meta = MLXArray([Int32(frontier + width), Int32(frontier), Int32(width), bound])
            if last != nil || windows.count < scalarCacheLimit {
                windows[bound] = (frontier, width, meta)
            }
            return meta
        }
    }

    private static func cachedLaunch(
        for key: LaunchKey, build: () -> MLXFast.MLXFastKernel.Launch
    ) -> MLXFast.MLXFastKernel.Launch {
        cacheLock.withLock {
            if let cached = launchCache[key] { return cached }
            let launch = build()
            if launchCache.count < launchCacheLimit {
                launchCache[key] = launch
            }
            return launch
        }
    }

    private static func cachedScale(_ scale: Float) -> MLXArray {
        let key = scale.bitPattern
        return cacheLock.withLock {
            if let cached = scaleCache[key] { return cached }
            let array = MLXArray([scale])
            if scaleCache.count < scalarCacheLimit {
                scaleCache[key] = array
            }
            return array
        }
    }

    private static func cachedVBase(_ valueOffset: Int) -> MLXArray {
        cacheLock.withLock {
            if let cached = vbaseCache[valueOffset] { return cached }
            let array = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
            if vbaseCache.count < scalarCacheLimit {
                vbaseCache[valueOffset] = array
            }
            return array
        }
    }

    /// Fused write + direct paged exact-vector SDPA + sigmoid output gate for
    /// a single-segment, unquantized, windowless, `baseOffset == 0` row.
    ///
    /// - Parameters:
    ///   - queries: `[1, HQ, L, 256]` rotated queries (`bfloat16` or `float16`).
    ///   - keys: `[1, KVH, L, 256]` rotated new keys (same dtype).
    ///   - values: `[1, KVH, L, 256]` new values (may be non-contiguous, same dtype).
    ///   - gate: `[1, L, HQ, 256]` output gate view (may be non-contiguous, same dtype).
    ///   - group: Owning segmented native `PagedKVGroup`.
    ///   - segment: The single `PagedKVSegment` holding every page in `plan.table`.
    ///   - plan: Cached page-table plan for `row` (already covering `0 ..< frontier + L`).
    ///   - pages: Host table of that same row after the reservation.
    ///   - offsets: The layer's pre-write device position snapshot.
    ///   - writeSlots: Physical slot indices `page * 16 + slot` reserved for `frontier ..< frontier + L`.
    ///   - frontier: Logical token count BEFORE writing these `L` tokens.
    ///   - scale: Attention scale (`headDim^-0.5`).
    /// - Returns: Gated output and, when fused, the advanced position. Nil
    ///   (without touching `group.writeFence`) if not eligible.
    static func writeAndAttendGated(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        gate: MLXArray,
        group: PagedKVGroup,
        segment: PagedKVSegment,
        plan: PagedSelectedGather.Plan,
        pages: [Int32],
        offsets: MLXArray,
        writeSlots: [Int32],
        frontier: Int,
        scale: Float,
        prework: Qwen4QKPrework? = nil
    ) -> (output: MLXArray, nextOffsets: MLXArray?)? {
        guard isEnabled,
            Device.defaultDevice().deviceType == .gpu,
            group.key.quantization == nil,
            !group.key.isAsymmetric,
            group.pageSize == pageSize,
            group.key.headDim == headDim,
            group.key.valueHeadDim == headDim,
            queries.ndim == 4, keys.ndim == 4, values.ndim == 4, gate.ndim == 4,
            queries.dim(0) == 1, keys.dim(0) == 1, values.dim(0) == 1,
            gate.dim(0) == 1,
            queries.dtype == .bfloat16 || queries.dtype == .float16,
            keys.dtype == queries.dtype, values.dtype == queries.dtype,
            gate.dtype == queries.dtype, group.dtype == queries.dtype
        else { return nil }

        let qH = queries.dim(1)
        let qL = queries.dim(2)
        let kvH = keys.dim(1)
        let totalKeys = frontier + qL
        guard (1 ... 8).contains(qL),
            writeSlots.count == qL,
            queries.dim(3) == headDim, keys.dim(2) == qL, keys.dim(3) == headDim,
            values.dim(1) == kvH, values.dim(2) == qL, values.dim(3) == headDim,
            gate.dim(1) == qL, gate.dim(2) == qH, gate.dim(3) == headDim,
            kvH > 0, qH % kvH == 0,
            frontier >= 0, totalKeys >= qL, totalKeys <= maximumKeys,
            plan.table.size * pageSize >= totalKeys
        else { return nil }

        let bound0 = Int32(segment.pages.lowerBound)
        let segPageCount = Int32(segment.pages.count)
        let verifyPlan = verifyPlanEnabled && (2 ... 4).contains(qL) && qH == 16 && kvH == 2
            && offsets.dtype == .int32 && offsets.ndim == 1 && offsets.dim(0) == 1
            && pages.count == plan.table.size
        var packedWriteSlots = [Int32](repeating: 0, count: verifyPlan ? 0 : max(8, qL * 2))
        for t in 0 ..< qL {
            let physical = writeSlots[t]
            let physPage = physical / Int32(pageSize)
            let localPage = physPage - bound0
            let slot = physical % Int32(pageSize)
            guard localPage > 0, localPage < segPageCount, slot >= 0, slot < Int32(pageSize)
            else { return nil }
            if verifyPlan {
                // The plan is keyed by this row's tableVersion. Check every
                // address against the slot granted by reserveNativeWriteSlots,
                // including a window crossing discontiguous physical pages.
                let position = frontier + t
                guard pages[position / pageSize] == physPage, position % pageSize == Int(slot)
                else { return nil }
            } else {
                packedWriteSlots[t * 2] = localPage
                packedWriteSlots[t * 2 + 1] = slot
            }
        }

        // The fast launch addresses a page's rows with 32-bit offsets.
        let fast = verifyPlan && fastActive(queries.dtype) && segPageCount <= fastMaximumPages
        let fused = fast ? prework.flatMap {
            preworkActive(queries.dtype) && preworkFits($0, queries: queries, keys: keys) ? $0 : nil
        } : nil

        let meta = verifyPlan
            ? windowMeta(frontier: frontier, width: qL, bound: bound0)
            : MLXArray([Int32(totalKeys), Int32(frontier), Int32(qL), bound0, 0, 0, 0, 0])
        let vbase = cachedVBase(segment.valueOffset)
        let positionsOrSlots = verifyPlan ? offsets : MLXArray(packedWriteSlots)
        let scaleArray = cachedScale(scale)

        let launch = launch(
            dtype: queries.dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: verifyPlan, fast: fast,
            rotaryDim: fused?.rotaryDim ?? 0)
        // This only builds a lazy node. Decline before publishing the fence
        // if construction fails. Never retry a write after evaluation starts.
        guard let outputs = try? withError({
            launch(
                fused.map {
                    [
                        $0.rawQueries, $0.rawKeys, values, gate, segment.storage,
                        plan.table, positionsOrSlots, meta, vbase,
                        group.writeFence, scaleArray, $0.queryNorm, $0.keyNorm,
                        cachedScale($0.eps), cachedScale($0.logBase),
                    ]
                } ?? [
                    queries, keys, values, gate, segment.storage,
                    plan.table, positionsOrSlots, meta, vbase,
                    group.writeFence, scaleArray,
                ])
        }), outputs.count == (verifyPlan ? 3 : 2) else { return nil }

        group.writeFence = outputs[1]
        record(width: qL)
        return (outputs[0], verifyPlan ? outputs[2] : nil)
    }

    /// Paired 8-row (`qL = 8`) fused write + direct paged exact-vector causal SDPA +
    /// sigmoid output gate for two lockstep 4-token verify windows (Window A `t=0..3`
    /// attending `0..frontier+t` and writing `frontier..<frontier+4`; Window B `t=4..7`
    /// attending `0..frontier+t` and writing reserved-ahead `frontier+4..<frontier+8`).
    /// Preserves Window A rollback safety (B's slots are strictly ahead of A's frontier),
    /// cuts QSA SDPA launches & historical KV scans in half, and uses 13.4 KiB TGP (<16 KiB)
    /// with 0 B register spill on `applegpu_g17s`. Kill: `DARKBLOOM_QWEN4_QSA_PAIR8_SDPA=0`.
    package static func writeAndAttendGatedPair8(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        gate: MLXArray,
        group: PagedKVGroup,
        segment: PagedKVSegment,
        plan: PagedSelectedGather.Plan,
        pages: [Int32],
        offsets: MLXArray,
        writeSlotsA: [Int32],
        writeSlotsB: [Int32],
        frontier: Int,
        scale: Float,
        prework: Qwen4QKPrework? = nil
    ) -> (output: MLXArray, nextOffsetsA: MLXArray, nextOffsetsB: MLXArray, sums: MLXArray, foldedQK: Bool)? {
        guard pair8Active(queries.dtype),
            Device.defaultDevice().deviceType == .gpu,
            group.key.quantization == nil,
            !group.key.isAsymmetric,
            group.pageSize == pageSize,
            group.key.headDim == headDim,
            group.key.valueHeadDim == headDim,
            queries.ndim == 4, keys.ndim == 4, values.ndim == 4, gate.ndim == 4,
            queries.shape == [1, 16, 8, headDim],
            keys.shape == [1, 2, 8, headDim],
            values.shape == [1, 2, 8, headDim],
            gate.shape == [1, 8, 16, headDim],
            queries.dtype == .bfloat16 || queries.dtype == .float16,
            keys.dtype == queries.dtype, values.dtype == queries.dtype,
            gate.dtype == queries.dtype, group.dtype == queries.dtype,
            offsets.dtype == .int32, offsets.ndim == 1, offsets.dim(0) == 1,
            writeSlotsA.count == 4, writeSlotsB.count == 4,
            frontier >= 0, frontier + 8 <= maximumKeys,
            plan.table.size * pageSize >= frontier + 8,
            pages.count == plan.table.size
        else { return nil }

        let bound0 = Int32(segment.pages.lowerBound)
        let segPageCount = Int32(segment.pages.count)
        guard segPageCount <= fastMaximumPages else { return nil }
        for t in 0 ..< 8 {
            let physical = t < 4 ? writeSlotsA[t] : writeSlotsB[t - 4]
            let physPage = physical / Int32(pageSize)
            let localPage = physPage - bound0
            let slot = physical % Int32(pageSize)
            let position = frontier + t
            guard localPage > 0, localPage < segPageCount,
                slot >= 0, slot < Int32(pageSize),
                pages[position / pageSize] == physPage,
                position % pageSize == Int(slot)
            else { return nil }
        }

        let meta = windowMeta(frontier: frontier, width: 8, bound: bound0)
        let vbase = cachedVBase(segment.valueOffset)
        let scaleArray = cachedScale(scale)
        let folded = prework.flatMap {
            pair8QKActive(queries.dtype) && pair8QKFits($0, dtype: queries.dtype) ? $0 : nil
        }
        guard let outputs = try? withError({ () -> [MLXArray] in
            if let folded {
                if pair8PrefetchEnabled,
                    let pfW = CBv2LateGate.prefetchWeight?.weight, pfW.nbytes == 8_388_608,
                    cacheLock.withLock({ pair8PrefetchVerified[queries.dtype] == true })
                {
                    let raw = pair8QKPrefetchLaunch(dtype: queries.dtype)([
                        folded.rawQueries, folded.rawKeys, values, gate, segment.storage,
                        plan.table, offsets, meta, vbase, group.writeFence, scaleArray,
                        folded.queryNorm, folded.keyNorm, cachedScale(folded.eps),
                        cachedScale(folded.logBase), pfW,
                    ])
                    return raw.count == 6 ? Array(raw[0 ..< 5]) : []
                }
                return pair8QKLaunch(dtype: queries.dtype)([
                    folded.rawQueries, folded.rawKeys, values, gate, segment.storage,
                    plan.table, offsets, meta, vbase, group.writeFence, scaleArray,
                    folded.queryNorm, folded.keyNorm, cachedScale(folded.eps),
                    cachedScale(folded.logBase),
                ])
            }
            return pair8Launch(dtype: queries.dtype)([
                queries, keys, values, gate, segment.storage,
                plan.table, offsets, meta, vbase, group.writeFence, scaleArray,
            ])
        }), outputs.count == 5 else { return nil }

        group.writeFence = outputs[1]
        record(width: 8)
        return (outputs[0], outputs[2], outputs[3], outputs[4], folded != nil)
    }

    private static func pair8QKLaunch(dtype: DType, form: Int? = nil) -> MLXFast.MLXFastKernel.Launch {
        let form = form ?? cacheLock.withLock { pair8QKForm[dtype] ?? 0 }
        return cachedLaunch(
            for: LaunchKey(
                dtype: dtype, kvH: 2, qH: 16, qL: 8, verifyPlan: true, fast: true, rotaryDim: 64,
                variant: form)
        ) {
            (pair8RegQ[form]?.kernel ?? pair8QKKernel).prepare(
                template: [
                    ("T", dtype), ("KVH", 2), ("HQ", 16), ("GQA", 8), ("HPT", 2), ("ROT", 64),
                ],
                grid: (1024 * 8, 4, 1),
                threadGroup: (1024, 1, 1),
                outputShapes: [
                    [1, 8, 16 * headDim], [1], [1], [1], [8 * 16 * (headDim / 8)],
                ],
                outputDTypes: [dtype, .int32, .int32, .int32, .float32])
        }
    }

    static func writeAndAttendGatedWide(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray,
        group: PagedKVGroup, segment: PagedKVSegment, plan: PagedSelectedGather.Plan,
        pages: [Int32], offsets: MLXArray, writeSlots: [Int32], frontier: Int, scale: Float
    ) -> (output: MLXArray, nextOffsets: MLXArray?)? {
        let width = queries.ndim == 4 ? queries.dim(2) : 0
        guard wideActive(queries.dtype, width: width),
            Device.defaultDevice().deviceType == .gpu,
            group.key.quantization == nil, !group.key.isAsymmetric,
            group.pageSize == pageSize,
            group.key.headDim == headDim, group.key.valueHeadDim == headDim,
            keys.ndim == 4, values.ndim == 4, gate.ndim == 4,
            queries.shape == [1, 16, width, headDim],
            keys.shape == [1, 2, width, headDim], values.shape == [1, 2, width, headDim],
            gate.shape == [1, width, 16, headDim],
            keys.dtype == queries.dtype, values.dtype == queries.dtype,
            gate.dtype == queries.dtype, group.dtype == queries.dtype,
            offsets.dtype == .int32, offsets.ndim == 1, offsets.dim(0) == 1,
            writeSlots.count == width, frontier >= 0, frontier + width <= maximumKeys,
            plan.table.size * pageSize >= frontier + width, pages.count == plan.table.size,
            let launch = wideLaunch(dtype: queries.dtype, width: width, scale: scale)
        else { return nil }
        let bound0 = Int32(segment.pages.lowerBound)
        let segPageCount = Int32(segment.pages.count)
        guard segPageCount <= fastMaximumPages else { return nil }
        for t in 0 ..< width {
            let physical = writeSlots[t]
            let physPage = physical / Int32(pageSize)
            let localPage = physPage - bound0
            let slot = physical % Int32(pageSize)
            let pos = frontier + t
            guard localPage > 0, localPage < segPageCount, slot >= 0, slot < Int32(pageSize),
                pages[pos / pageSize] == physPage, pos % pageSize == Int(slot)
            else { return nil }
        }
        let meta = windowMeta(frontier: frontier, width: width, bound: bound0)
        let vbase = cachedVBase(segment.valueOffset)
        guard let outputs = try? withError({
            launch([
                queries, keys, values, gate, segment.storage,
                plan.table, offsets, meta, vbase, group.writeFence, cachedScale(scale),
            ])
        }), outputs.count == 3 || outputs.count == 5 else { return nil }
        group.writeFence = outputs[1]
        record(width: width)
        return (outputs[0], outputs.count == 3 ? outputs[2] : outputs[3])
    }

    private static func pair8Launch(dtype: DType) -> MLXFast.MLXFastKernel.Launch {
        cachedLaunch(
            for: LaunchKey(
                dtype: dtype, kvH: 2, qH: 16, qL: 8, verifyPlan: true, fast: true, rotaryDim: 0)
        ) {
            pair8VerifyKernel.prepare(
                template: [
                    ("T", dtype), ("KVH", 2), ("HQ", 16), ("GQA", 8), ("HPT", 2),
                ],
                grid: (1024 * 8, 4, 1),
                threadGroup: (1024, 1, 1),
                outputShapes: [
                    [1, 8, 16 * headDim], [1], [1], [1], [8 * 16 * (headDim / 8)],
                ],
                outputDTypes: [dtype, .int32, .int32, .int32, .float32])
        }
    }

    private static func launch(
        dtype: DType, kvH: Int, qH: Int, qL: Int, verifyPlan: Bool, fast: Bool,
        rotaryDim: Int = 0, use16K: Bool? = nil, useW3: Bool? = nil
    ) -> MLXFast.MLXFastKernel.Launch {
        let wantW3 = fast && qL == 3 && w3H1U1Requested
            && (useW3 ?? w3Active(dtype, prework: rotaryDim > 0))
        let want16K = !wantW3 && fast
            && (use16K ?? (rotaryDim > 0 ? prework16KActive(dtype) : fast16KActive(dtype)))
        return cachedLaunch(
            for: LaunchKey(
                dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: verifyPlan, fast: fast,
                rotaryDim: rotaryDim, variant: wantW3 ? 2 : want16K ? 1 : 0)
        ) {
            let gqa = qH / kvH
            let shape = wantW3
                ? (hpt: 1, unr: 1)
                : fast ? fastShape(width: qL) : (hpt: (qL >= 3 && gqa % 2 == 0) ? 2 : 1, unr: 1)
            let outputShape = [1, qL, qH * headDim]
            var template: [(String, any KernelTemplateArg)] = [
                ("T", dtype),
                ("KVH", kvH),
                ("HQ", qH),
                ("GQA", gqa),
                ("HPT", shape.hpt),
                ("DO_CAUSAL", qL > 1),
            ]
            if fast { template.append(("UNR", shape.unr)) }
            if fast && rotaryDim > 0 { template.append(("ROT", rotaryDim)) }
            let verifying =
                (tailVerified ? tailKernel : nil) ?? (lanesVerified ? lanesKernel : nil) ?? verifyKernel
            let fastKernel = wantW3
                ? (rotaryDim > 0 ? preworkKernelW3 : fastVerifyKernelW3)
                : rotaryDim > 0
                ? (want16K ? preworkKernel16K : preworkKernel)
                : (want16K ? fastVerifyKernel16K : fastVerifyKernel)
            return (fast ? fastKernel : verifyPlan ? verifying : kernel).prepare(
                template: template,
                grid: (1024 * (qH / shape.hpt), qL, 1),
                threadGroup: (1024, 1, 1),
                outputShapes: verifyPlan ? [outputShape, [1], [1]] : [outputShape, [1]],
                outputDTypes: verifyPlan ? [dtype, .int32, .int32] : [dtype, .int32])
        }
    }

    private static let kernelHeader = """
        struct PagedDirectSigmoid {
          template <typename U>
          U operator()(U x) thread {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
          }
        };

        template <typename T>
        inline void paged_direct_load8_aligned(const device T* ptr, thread float* out) {
          for (int i = 0; i < 8; ++i) {
            out[i] = float(ptr[i]);
          }
        }

        template <>
        inline void paged_direct_load8_aligned<half>(const device half* ptr, thread float* out) {
          uint4 packed = *((const device uint4*)(ptr));
          ushort2 a = as_type<ushort2>(packed.x);
          ushort2 b = as_type<ushort2>(packed.y);
          ushort2 c = as_type<ushort2>(packed.z);
          ushort2 d = as_type<ushort2>(packed.w);
          out[0] = float(as_type<half>(a.x));
          out[1] = float(as_type<half>(a.y));
          out[2] = float(as_type<half>(b.x));
          out[3] = float(as_type<half>(b.y));
          out[4] = float(as_type<half>(c.x));
          out[5] = float(as_type<half>(c.y));
          out[6] = float(as_type<half>(d.x));
          out[7] = float(as_type<half>(d.y));
        }

        template <>
        inline void paged_direct_load8_aligned<bfloat16_t>(
            const device bfloat16_t* ptr, thread float* out) {
          uint4 packed = *((const device uint4*)(ptr));
          ushort2 a = as_type<ushort2>(packed.x);
          ushort2 b = as_type<ushort2>(packed.y);
          ushort2 c = as_type<ushort2>(packed.z);
          ushort2 d = as_type<ushort2>(packed.w);
          out[0] = float(as_type<bfloat16_t>(a.x));
          out[1] = float(as_type<bfloat16_t>(a.y));
          out[2] = float(as_type<bfloat16_t>(b.x));
          out[3] = float(as_type<bfloat16_t>(b.y));
          out[4] = float(as_type<bfloat16_t>(c.x));
          out[5] = float(as_type<bfloat16_t>(c.y));
          out[6] = float(as_type<bfloat16_t>(d.x));
          out[7] = float(as_type<bfloat16_t>(d.y));
        }

        template <typename T>
        inline void paged_direct_copy8_to_seg(
            device T* dst,
            const device T* src_base,
            int64_t base_off,
            int64_t step) {
          for (int i = 0; i < 8; ++i) {
            dst[i] = src_base[base_off + int64_t(i) * step];
          }
        }

        template <>
        inline void paged_direct_copy8_to_seg<half>(
            device half* dst,
            const device half* src_base,
            int64_t base_off,
            int64_t step) {
          ushort2 a = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(0) * step]),
              as_type<ushort>(src_base[base_off + int64_t(1) * step]));
          ushort2 b = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(2) * step]),
              as_type<ushort>(src_base[base_off + int64_t(3) * step]));
          ushort2 c = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(4) * step]),
              as_type<ushort>(src_base[base_off + int64_t(5) * step]));
          ushort2 d = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(6) * step]),
              as_type<ushort>(src_base[base_off + int64_t(7) * step]));
          uint4 packed;
          packed.x = as_type<uint>(a);
          packed.y = as_type<uint>(b);
          packed.z = as_type<uint>(c);
          packed.w = as_type<uint>(d);
          *((device uint4*)(dst)) = packed;
        }

        template <>
        inline void paged_direct_copy8_to_seg<bfloat16_t>(
            device bfloat16_t* dst,
            const device bfloat16_t* src_base,
            int64_t base_off,
            int64_t step) {
          ushort2 a = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(0) * step]),
              as_type<ushort>(src_base[base_off + int64_t(1) * step]));
          ushort2 b = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(2) * step]),
              as_type<ushort>(src_base[base_off + int64_t(3) * step]));
          ushort2 c = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(4) * step]),
              as_type<ushort>(src_base[base_off + int64_t(5) * step]));
          ushort2 d = ushort2(
              as_type<ushort>(src_base[base_off + int64_t(6) * step]),
              as_type<ushort>(src_base[base_off + int64_t(7) * step]));
          uint4 packed;
          packed.x = as_type<uint>(a);
          packed.y = as_type<uint>(b);
          packed.z = as_type<uint>(c);
          packed.w = as_type<uint>(d);
          *((device uint4*)(dst)) = packed;
        }
        """

    /// Whether MLX tracks the page buffer as an output of these launches. It is
    /// ONE buffer for every attention layer, so tracked, any later launch that
    /// touches a page waits for the LAST layer written before it, whichever
    /// layer it needs: a window computed beside the pass in flight then runs
    /// behind that pass. The real order is the `previous` -> `fence` chain, which
    /// every reader and writer of the pages consumes (`PagedKVGroup.writeFence`)
    /// and MLX tracks like any array.
    static let tracksPages: Bool =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PAGES_TRACKED"] == "1"

    private static func pageKernel(
        name: String, inputNames: [String], outputNames: [String], source: String, header: String
    ) -> MLXFast.MLXFastKernel {
        guard !tracksPages else {
            return MLXFast.metalKernel(
                name: name, inputNames: inputNames, outputNames: outputNames, source: source,
                header: header, ensureRowContiguous: false, mutableInputs: ["segment"])
        }
        return MLXFast.metalKernel(
            name: name + "_chained",
            inputNames: inputNames.map { $0 == "segment" ? "pages_in" : $0 },
            outputNames: outputNames,
            source: "device T* segment = (device T*)(pages_in);\n" + source, header: header,
            ensureRowContiguous: false)
    }

    private static let kernel = pageKernel(
        name: "cbv2_paged_direct_sdpa_vector_gated",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "write_slots", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence"],
        source: kernelSource,
        header: kernelHeader)

    private static let verifyKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: kernelSource,
        header: kernelHeader + "\n#define CBV2_PAGED_VERIFY_PLAN 1\n")

    /// `verifyKernel` with the end of every output tile spread over lanes: lane
    /// j < 8 divides, gates and writes value j, where lane 0 took all eight in
    /// turn. The same operations on the same values. Compared with
    /// `verifyKernel` at load (`preCheckLanes`); a difference or a failed
    /// launch keeps it. Kill: `DARKBLOOM_QWEN4_SDPA_GATE_LANES=0`.
    nonisolated(unsafe) private static var lanesVerified = false
    private static let lanesKernel: MLXFast.MLXFastKernel? = {
        func replacing(_ text: String, _ old: String, _ new: String) -> String? {
            text.components(separatedBy: old).count == 2
                ? text.replacingOccurrences(of: old, with: new) : nil
        }
        let quotient = "total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);"
        guard let first = replacing(kernelSource, "out_vals[j] = " + quotient, "out_vals[j] = acc;"),
            let both = replacing(first, "out_vals[4 + j] = " + quotient, "out_vals[4 + j] = acc;"),
            let end = both.range(of: "if (simd_lid == 0) {\n    const int qh"),
            both.components(separatedBy: "if (simd_lid == 0) {\n    const int qh").count == 2
        else { return nil }
        return pageKernel(
            name: "cbv2_paged_verify_sdpa_vector_gated_lanes",
            inputNames: [
                "q", "k", "v", "gate", "segment",
                "table", "offsets", "meta", "vbase",
                "previous", "scale",
            ],
            outputNames: ["out", "fence", "next_offsets"],
            source: both[..<end.lowerBound] + """
                float mine = out_vals[0];
                  _Pragma("clang loop unroll(full)")
                  for (int j = 1; j < 8; ++j) mine = simd_lid == uint(j) ? out_vals[j] : mine;
                  if (simd_lid < 8) {
                    const int qh = q_head_base + h;
                    const size_t o_base =
                        (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                    const int64_t gb =
                        int64_t(q_seq_idx) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0) * g_s3;
                    PagedDirectSigmoid sig;
                    const T attn_val = static_cast<T>(
                        total_sum == 0.0f ? mine : metal::precise::divide(mine, total_sum));
                    const T g_val = gate[gb + int64_t(simd_lid) * g_s3];
                    out[o_base + size_t(simd_lid)] = attn_val * sig(g_val);
                  }
                }
                """,
            header: kernelHeader + "\n#define CBV2_PAGED_VERIFY_PLAN 1\n")
    }()

    /// `verifyKernel` with a shorter end. The page index of a SIMD group's next
    /// key is read one key ahead. The cross-SIMD-group reduction moves up to
    /// six value chunks through threadgroup memory per barrier (the four-bank
    /// buffer took one barrier per four; two heads: five barriers, not seven),
    /// and lane 8h + j finishes value j of head h (division, gate, product),
    /// so both heads' tails run at once. Every value's operations and order
    /// are unchanged. Bench (us a launch, 580 / 790 keys): 2 rows 14.18 ->
    /// 13.90 / 17.41 -> 17.13; 3 rows 18.34 -> 17.50 / 21.67 -> 20.75; 4 rows
    /// 18.35 -> 17.58 / 21.77 -> 20.86, all bits equal. Compared with
    /// `verifyKernel` at load (`preCheckTail`); a difference or a failed launch
    /// keeps the lanes or stock kernel. Kill: `DARKBLOOM_QWEN4_SDPA_TAIL=0`.
    nonisolated(unsafe) private static var tailVerified = false
    private static let tailKernel: MLXFast.MLXFastKernel? = {
        func replacing(_ text: String, _ old: String, _ new: String) -> String? {
            text.components(separatedBy: old).count == 2
                ? text.replacingOccurrences(of: old, with: new) : nil
        }
        let marker = "// Cross-simdgroup"
        guard
            let declared = replacing(
                kernelSource,
                """
                threadgroup float outputs[4][BN * BD];
                threadgroup float max_scores[BN];
                threadgroup float sum_exp_scores[BN];
                """,
                """
                constexpr int CAP = 6;
                threadgroup float xch[CAP * BN * BD];
                threadgroup float xms[2 * HPT * BN];
                """),
            let paged = replacing(
                declared,
                """
                int i = int(simd_gid);
                for (; i < hist_limit; i += BN) {
                  const int page = table[i >> 4];
                """,
                """
                int i = int(simd_gid);
                int page_next = i < hist_limit ? table[i >> 4] : 0;
                for (; i < hist_limit; i += BN) {
                  const int page = page_next;
                  if (i + BN < hist_limit) page_next = table[(i + BN) >> 4];
                """),
            let end = paged.range(of: marker), paged.components(separatedBy: marker).count == 2
        else { return nil }
        return pageKernel(
            name: "cbv2_paged_verify_sdpa_vector_gated_tail",
            inputNames: [
                "q", "k", "v", "gate", "segment",
                "table", "offsets", "meta", "vbase",
                "previous", "scale",
            ],
            outputNames: ["out", "fence", "next_offsets"],
            source: paged[..<end.lowerBound] + """
                // Cross-simdgroup reduction: every head's eight value chunks go through
                // threadgroup memory CAP chunks at a time (sdpa_vector's order per value).
                const int64_t g_s1 = gate_strides[1];
                const int64_t g_s2 = gate_strides[2];
                const int64_t g_s3 = gate_strides[3];
                const int out_d0 = int(simd_gid) * 8;
                constexpr int CH = 8 * HPT;
                if (simd_lid == 0) {
                  _Pragma("clang loop unroll(full)")
                  for (int h = 0; h < HPT; ++h) {
                    xms[h * BN + int(simd_gid)] = max_score[h];
                    xms[(HPT + h) * BN + int(simd_gid)] = sum_exp_score[h];
                  }
                }
                float factor[HPT];
                float total_sum[HPT];
                float out_vals[HPT][8];
                _Pragma("clang loop unroll(full)")
                for (int c0 = 0; c0 < CH; c0 += CAP) {
                  if (c0 > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                  }
                  _Pragma("clang loop unroll(full)")
                  for (int c = 0; c < CAP; ++c) {
                    if (c0 + c < CH) {
                      xch[c * BN * BD + simd_lid * BD + simd_gid] = o[(c0 + c) / 8][(c0 + c) % 8];
                    }
                  }
                  threadgroup_barrier(mem_flags::mem_threadgroup);
                  if (c0 == 0) {
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < HPT; ++h) {
                      float ms = xms[h * BN + int(simd_lid)];
                      float new_max = simd_max(ms);
                      factor[h] = metal::fast::exp(ms - new_max);
                      total_sum[h] = simd_sum(xms[(HPT + h) * BN + int(simd_lid)] * factor[h]);
                    }
                  }
                  _Pragma("clang loop unroll(full)")
                  for (int c = 0; c < CAP; ++c) {
                    if (c0 + c < CH) {
                      out_vals[(c0 + c) / 8][(c0 + c) % 8] =
                          simd_sum(xch[c * BN * BD + simd_gid * BD + simd_lid] * factor[(c0 + c) / 8]);
                    }
                  }
                }
                // Lane 8h + j finishes value j of head h: its division, gate and product.
                float mine = out_vals[0][0];
                float mine_sum = total_sum[0];
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    if (h + j > 0 && simd_lid == uint(8 * h + j)) {
                      mine = out_vals[h][j];
                      mine_sum = total_sum[h];
                    }
                  }
                }
                if (simd_lid < uint(8 * HPT)) {
                  const int h = int(simd_lid) / 8;
                  const int j = int(simd_lid) % 8;
                  const int qh = q_head_base + h;
                  const size_t o_base =
                      (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                  const int64_t gb =
                      int64_t(q_seq_idx) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0) * g_s3;
                  PagedDirectSigmoid sig;
                  const T attn_val = static_cast<T>(
                      mine_sum == 0.0f ? mine : metal::precise::divide(mine, mine_sum));
                  const T g_val = gate[gb + int64_t(j) * g_s3];
                  out[o_base + size_t(j)] = attn_val * sig(g_val);
                }

                """,
            header: kernelHeader + "\n#define CBV2_PAGED_VERIFY_PLAN 1\n")
    }()

    /// The tail kernel against `verifyKernel` (`preCheckLanes`' windows).
    static func preCheckTail() throws -> Int? {
        tailVerified = false
        guard let tail = tailKernel else { return nil }
        let differing = try differingFromVerify(tail)
        tailVerified = differing == 0
        return differing
    }

    /// Both kernels on random windows of two to four tokens at two history
    /// lengths, every output word. Returns the differing values; nil: not run.
    static func preCheckLanes() throws -> Int? {
        lanesVerified = false
        guard let lanes = lanesKernel else { return nil }
        let differing = try differingFromVerify(lanes)
        lanesVerified = differing == 0
        return differing
    }

    /// `candidate` against `verifyKernel`: differing output values.
    private static func differingFromVerify(_ lanes: MLXFast.MLXFastKernel) throws -> Int {
        let (heads, kvHeads, pages) = (16, 2, 48)
        let half = pages * kvHeads * pageSize * headDim
        func random(_ shape: [Int], _ seed: Int, _ scale: Float) -> MLXArray {
            (MLXRandom.normal(shape, key: MLXRandom.key(UInt64(seed))) * scale).asType(.bfloat16)
        }
        var differing = 0
        for width in 2 ... 4 {
            for frontier in [509, 630] {
                let seed = 8_000 + width * 100 + frontier
                let queries = random([1, heads, width, headDim], seed, 1)
                let keys = random([1, kvHeads, width, headDim], seed + 1, 1)
                let values = random([1, kvHeads, width, headDim], seed + 2, 1)
                let gate = random([1, width, heads, headDim], seed + 3, 3)
                let table = MLXArray((0 ..< 41).map { Int32(1 + ($0 * 7) % 41) })
                let meta = MLXArray([Int32(frontier + width), Int32(frontier), Int32(width), 0])
                let perTile = width >= 3 ? 2 : 1
                let shape = [1, width, heads * headDim]
                func run(_ kernel: MLXFast.MLXFastKernel) -> MLXArray {
                    let storage = random([2 * half], seed + 4, 1)
                    return kernel(
                        [
                            queries, keys, values, gate, storage, table, MLXArray([Int32(frontier)]),
                            meta, cachedVBase(half), MLXArray([Int32(0)]), cachedScale(0.0625),
                        ],
                        template: [
                            ("T", DType.bfloat16), ("KVH", kvHeads), ("HQ", heads),
                            ("GQA", heads / kvHeads), ("HPT", perTile), ("DO_CAUSAL", true),
                        ],
                        grid: (1024 * heads / perTile, width, 1), threadGroup: (1024, 1, 1),
                        outputShapes: [shape, [1], [1]], outputDTypes: [.bfloat16, .int32, .int32])[0]
                }
                let (stock, spread) = (run(verifyKernel), run(lanes))
                eval(stock, spread)
                differing += notEqual(stock.view(dtype: .uint16), spread.view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
            }
        }
        return differing
    }

    private static let fastHeader = kernelHeader + """

        template <typename T>
        inline void paged_direct_unpack8(uint4 packed, thread float* out) {
          ushort2 a = as_type<ushort2>(packed.x);
          ushort2 b = as_type<ushort2>(packed.y);
          ushort2 c = as_type<ushort2>(packed.z);
          ushort2 d = as_type<ushort2>(packed.w);
          out[0] = float(as_type<T>(a.x));
          out[1] = float(as_type<T>(a.y));
          out[2] = float(as_type<T>(b.x));
          out[3] = float(as_type<T>(b.y));
          out[4] = float(as_type<T>(c.x));
          out[5] = float(as_type<T>(c.y));
          out[6] = float(as_type<T>(d.x));
          out[7] = float(as_type<T>(d.y));
        }

        inline void paged_direct_online_step(
            float score, const thread float* vv,
            thread float& ms, thread float& ses, thread float* acc) {
          float nm = max(ms, score);
          float fac = metal::fast::exp(ms - nm);
          float es = metal::fast::exp(score - nm);
          ms = nm;
          ses = ses * fac + es;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) acc[j] = acc[j] * fac + es * vv[j];
        }
        """

    private static let fastVerifyKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated_fast",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: fastKernelSource,
        header: fastHeader)

    private static let preworkKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated_qk",
        inputNames: [
            "xq", "xk", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale", "wq", "wk", "eps", "log_base",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: fastKernelSource,
        header: fastHeader + "\n#define CBV2_QK_PREWORK 1\n")

    private static let fastVerifyKernel16K = pageKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated_fast_16k",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: fastKernelSource16K,
        header: fastHeader)

    private static let preworkKernel16K = pageKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated_qk_16k",
        inputNames: [
            "xq", "xk", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale", "wq", "wk", "eps", "log_base",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: fastKernelSource16K,
        header: fastHeader + "\n#define CBV2_QK_PREWORK 1\n")

    /// `fastKernelSource` with the final per-dimension `simd_sum` loop as one butterfly:
    /// `cbv2_w3_lane_sum8` leaves lane l with simd_sum(v[l % 8]), the same additions
    /// (strides 1, 2, 4, 8, 16) with the first three steps shared. nil when the stock loop
    /// is not found exactly once.
    private static let fastKernelSourceW3: String? = {
        let stock = """
              float acc = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                const float total = simd_sum(x[h][j]);
                acc = int(simd_lid & 7u) == j ? total : acc;
              }

            """
        guard fastKernelSource.components(separatedBy: stock).count == 2 else { return nil }
        return fastKernelSource.replacingOccurrences(
            of: stock, with: "  float acc = cbv2_w3_lane_sum8(x[h], simd_lid);\n")
    }()

    private static let w3LaneHeader = """

        template <int M, int STRIDE>
        struct Cbv2W3LaneHalve {
          __attribute__((always_inline)) static inline float run(const thread float* v, uint lane) {
            const bool upper = (lane & uint(STRIDE)) != 0u;
            float next[M / 2];
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < M / 2; ++i) {
              const float va = v[2 * i], vb = v[2 * i + 1];
              const float keep = select(va, vb, upper);
              const float send = select(vb, va, upper);
              next[i] = keep + simd_shuffle_xor(send, ushort(STRIDE));
            }
            return Cbv2W3LaneHalve<M / 2, 2 * STRIDE>::run(next, lane);
          }
        };
        template <int STRIDE>
        struct Cbv2W3LaneHalve<1, STRIDE> {
          __attribute__((always_inline)) static inline float run(const thread float* v, uint) {
            float x = v[0];
            _Pragma("clang loop unroll(full)")
            for (int s = STRIDE; s < 32; s *= 2) x = x + simd_shuffle_xor(x, ushort(s));
            return x;
          }
        };
        __attribute__((always_inline)) inline float cbv2_w3_lane_sum8(const thread float* v, uint lane) {
          return Cbv2W3LaneHalve<8, 1>::run(v, lane);
        }

        """

    private static let fastVerifyKernelW3 = pageKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated_fast_w3",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: fastKernelSourceW3 ?? fastKernelSource,
        header: fastHeader + w3LaneHeader)

    private static let preworkKernelW3 = pageKernel(
        name: "cbv2_paged_verify_sdpa_vector_gated_qk_w3",
        inputNames: [
            "xq", "xk", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale", "wq", "wk", "eps", "log_base",
        ],
        outputNames: ["out", "fence", "next_offsets"],
        source: fastKernelSourceW3 ?? fastKernelSource,
        header: fastHeader + w3LaneHeader + "\n#define CBV2_QK_PREWORK 1\n")

    private static let pair8VerifyKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_pair8_pipe",
        inputNames: [
            "q", "k", "v", "gate", "segment",
            "table", "offsets", "meta", "vbase",
            "previous", "scale",
        ],
        outputNames: ["out", "fence", "next_offsets_a", "next_offsets_b", "out_sums"],
        source: pair8PipeKernelSource,
        header: fastHeader)

    static let wideWidths: [Int] = CBv2CopiedWide.widths.sorted()
    static let wideEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_QSA_WIDE_SDPA"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    static let wideRegMode: String = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_QSA_WIDE_SDPA_REG"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "race"
        if ["0", "false", "off", "no"].contains(raw) { return "off" }
        return raw == "force" ? "force" : "race"
    }()
    private struct WideKey: Hashable { let dtype: DType; let width: Int }
    nonisolated(unsafe) private static var wideVerdicts: [WideKey: Bool] = [:]
    nonisolated(unsafe) private static var wideSelected: [
        WideKey: (launch: WidePlan, scaledQuery: Bool)
    ] = [:]
    static func wideActive(_ dtype: DType, width: Int) -> Bool {
        isEnabled && wideEnabled && wideKernels[width] != nil
            && cacheLock.withLock { wideVerdicts[WideKey(dtype: dtype, width: width)] == true }
    }

    static func wideSource(width: Int) -> String? {
        guard wideWidths.contains(width) else { return nil }
        var source = pair8PipeKernelSource
        let half = width / 2
        var edits: [(String, String, Int)] = [
            (
                "const int vec_d = vidx & 31, row_t = vidx >> 5, wh = row_t >> 3, wt = row_t & 7;",
                "const int vec_d = vidx & 31, row_t = vidx >> 5, wh = row_t / \(width), wt = row_t % \(width);",
                1
            ),
            ("KVH * 8 * 32", "KVH * \(width) * 32", 1),
            ("next_offsets_a[0] = off0 + 4;", "next_offsets_a[0] = off0 + \(half);", 1),
            ("next_offsets_b[0] = off0 + 8;", "next_offsets_b[0] = off0 + \(width);", 1),
            (
                "const int limit_a = frontier + q_pair_idx + 1, limit_b = frontier + q_pair_idx + 5;",
                "const int limit_a = frontier + q_pair_idx + 1, limit_b = frontier + q_pair_idx + \(half + 1);",
                1
            ),
            ("q_pair_idx + (qi / HPT) * 4", "q_pair_idx + (qi / HPT) * \(half)", 3),
        ]
        if width > 32 {
            edits.append(("if (i < limit_b) {", "for (; i < limit_b; i += BN) {", 1))
        }
        for (from, to, count) in edits {
            guard source.components(separatedBy: from).count == count + 1 else { return nil }
            source = source.replacingOccurrences(of: from, with: to)
        }
        return source
    }

    private static let wideInputNames = [
        "q", "k", "v", "gate", "segment", "table", "offsets", "meta", "vbase", "previous", "scale",
    ]
    private static let wideKernels: [Int: MLXFast.MLXFastKernel] = {
        var kernels: [Int: MLXFast.MLXFastKernel] = [:]
        for width in wideWidths {
            guard let source = wideSource(width: width) else { continue }
            kernels[width] = pageKernel(
                name: "cbv2_paged_verify_sdpa_wide\(width)", inputNames: wideInputNames,
                outputNames: ["out", "fence", "next_offsets_a", "next_offsets_b", "out_sums"],
                source: source, header: fastHeader)
        }
        return kernels
    }()

    private static let wideRegKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_wide_reg",
        inputNames: wideInputNames,
        outputNames: ["out", "fence", "next_offsets"],
        source: wideRegKernelSource,
        header: fastHeader)

    private static let wideRegKernelSource = """
        constexpr int BN = 32, BD = 32, D = 256, S = 16, NQ = HPT, RB = REDUCE_BLOCK;
        threadgroup float outputs[RB][BN * BD];
        const int hg_idx = int(threadgroup_position_in_grid.x);
        const int tok = int(threadgroup_position_in_grid.y);
        const uint lin = thread_index_in_threadgroup;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;
        const int pk = int(simd_gid) + 32 * int(simd_lid);
        const int page_raw = (pk < table_shape[0] * 16) ? table[pk >> 4] : 0;
        const int frontier = meta[1], bound0 = meta[3];
        const size_t v_offset = size_t(vbase[0]);
        if (hg_idx == 0 && tok == 0) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          for (int vidx = int(lin); vidx < KVH * W * 32; vidx += 1024) {
            const int vec_d = vidx & 31, row_t = vidx >> 5, wh = row_t / W, wt = row_t % W;
            const int pos = frontier + wt, wpage = table[pos >> 4] - bound0, wslot = pos & 15;
            const size_t dst = (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D + size_t(vec_d) * 8;
            paged_direct_copy8_to_seg<T>(segment + dst, k,
                int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3, k_s3);
            paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v,
                int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3, v_s3);
          }
          if (lin == 0u) {
            fence[0] = previous[0] + 1;
            next_offsets[0] = offsets[0] + W;
          }
        }
        const int q_head_base = hg_idx * HPT, kv_head_idx = q_head_base / GQA;
        const int my_page = page_raw - bound0, d0 = int(simd_lid) * 8;
        const float q_scale = scale[0];
        float o[NQ][8], max_score[NQ], sum_exp_score[NQ];
        float qv[QMODE == 1 ? NQ : 1][QMODE == 1 ? 8 : 1];
        uint4 qpk[QMODE == 2 ? NQ : 1];
        {
          const int64_t q_s1 = q_strides[1], q_s2 = q_strides[2], q_s3 = q_strides[3];
          const bool q_vec = (q_s3 == 1);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            const int qh = q_head_base + qi;
            const int64_t qb = int64_t(qh) * q_s1 + int64_t(tok) * q_s2 + int64_t(d0) * q_s3;
            uint4 raw;
            if (q_vec && (reinterpret_cast<ulong>(q + qb) & 15ul) == 0ul) {
              raw = *((const device uint4*)(q + qb));
            } else {
              vec<T, 4> a, b;
              _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
                a[j] = q[qb + int64_t(j) * q_s3];
                b[j] = q[qb + int64_t(4 + j) * q_s3];
              }
              raw = uint4(as_type<uint2>(a), as_type<uint2>(b));
            }
            if (QMODE == 1) {
              float tmp[8];
              paged_direct_unpack8<T>(raw, tmp);
              _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j) qv[qi][j] = q_scale * tmp[j];
            } else {
              qpk[qi] = raw;
            }
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j) o[qi][j] = 0.0f;
            max_score[qi] = -metal::numeric_limits<float>::max();
            sum_exp_score[qi] = 0.0f;
          }
        }
        const device T* kbase = segment + size_t(kv_head_idx * S * D + d0);
        const device T* vbase_p = kbase + v_offset;
        float buf[8];
        int i = int(simd_gid), it = 0;
        for (; i < frontier; i += BN, ++it) {
          const int lp = simd_shuffle(my_page, ushort(it));
          const size_t src = size_t(uint(lp) * uint(KVH * S * D)) + size_t(uint(i & 15) * uint(D));
          const uint4 kp = *((const device uint4*)(kbase + src));
          const uint4 vp = *((const device uint4*)(vbase_p + src));
          paged_direct_unpack8<T>(kp, buf);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            float s = 0.0f;
            if (QMODE == 1) {
              _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j) s += qv[qi][j] * buf[j];
            } else {
              const vec<T, 4> qa = as_type<vec<T, 4>>(qpk[qi].xy);
              const vec<T, 4> qb = as_type<vec<T, 4>>(qpk[qi].zw);
              _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) s += (q_scale * static_cast<float>(qa[j])) * buf[j];
              _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) s += (q_scale * static_cast<float>(qb[j])) * buf[4 + j];
            }
            sc[qi] = FOLD_MODE == 3 ? s : simd_sum(s);
          }
          if constexpr (FOLD_MODE == 3) {
            // Each lane combines the adjacent pair for one of the two
            // heads, then reduces that head with the same butterfly.
            static_assert(FOLD_MODE != 3 || NQ == 2, "Paired dot requires two heads");
            const bool odd_score = (simd_lid & 1u) != 0u;
            float dot_score = (odd_score ? sc[1] : sc[0])
              + simd_shuffle_xor(odd_score ? sc[0] : sc[1], ushort(1));
            _Pragma("clang loop unroll(full)")
            for (int bit = 2; bit < 32; bit *= 2)
              dot_score += simd_shuffle_xor(dot_score, ushort(bit));
            const float other = simd_shuffle_xor(dot_score, ushort(1));
            sc[0] = odd_score ? other : dot_score;
            sc[1] = odd_score ? dot_score : other;
          }
          paged_direct_unpack8<T>(vp, buf);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
        }
        const int limit = frontier + tok + 1;
        if (i < limit) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          const bool k_vec = (k_s3 == 1), v_vec = (v_s3 == 1);
          for (; i < limit; i += BN) {
            const int lt = i - frontier;
            const int64_t kb = int64_t(kv_head_idx) * k_s1 + int64_t(lt) * k_s2 + int64_t(d0) * k_s3;
            const int64_t vb = int64_t(kv_head_idx) * v_s1 + int64_t(lt) * v_s2 + int64_t(d0) * v_s3;
            if (k_vec && (reinterpret_cast<ulong>(k + kb) & 15ul) == 0ul)
              paged_direct_unpack8<T>(*((const device uint4*)(k + kb)), buf);
            else _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j)
              buf[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
            float sc[NQ];
            _Pragma("clang loop unroll(full)")
            for (int qi = 0; qi < NQ; ++qi) {
              float s = 0.0f;
              if (QMODE == 1) {
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j) s += qv[qi][j] * buf[j];
              } else {
                const vec<T, 4> qa = as_type<vec<T, 4>>(qpk[qi].xy);
                const vec<T, 4> qb = as_type<vec<T, 4>>(qpk[qi].zw);
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) s += (q_scale * static_cast<float>(qa[j])) * buf[j];
                _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) s += (q_scale * static_cast<float>(qb[j])) * buf[4 + j];
              }
              sc[qi] = FOLD_MODE == 3 ? s : simd_sum(s);
            }
            if constexpr (FOLD_MODE == 3) {
              // Each lane combines the adjacent pair for one of the two
              // heads, then reduces that head with the same butterfly.
              static_assert(FOLD_MODE != 3 || NQ == 2, "Paired dot requires two heads");
              const bool odd_score = (simd_lid & 1u) != 0u;
              float dot_score = (odd_score ? sc[1] : sc[0])
                + simd_shuffle_xor(odd_score ? sc[0] : sc[1], ushort(1));
              _Pragma("clang loop unroll(full)")
              for (int bit = 2; bit < 32; bit *= 2)
                dot_score += simd_shuffle_xor(dot_score, ushort(bit));
              const float other = simd_shuffle_xor(dot_score, ushort(1));
              sc[0] = odd_score ? other : dot_score;
              sc[1] = odd_score ? dot_score : other;
            }
            if (v_vec && (reinterpret_cast<ulong>(v + vb) & 15ul) == 0ul)
              paged_direct_unpack8<T>(*((const device uint4*)(v + vb)), buf);
            else _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j)
              buf[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
            _Pragma("clang loop unroll(full)")
            for (int qi = 0; qi < NQ; ++qi)
              paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
          }
        }
        const int out_d0 = int(simd_gid) * 8, jl = int(simd_lid & 7u);
        const int64_t g_s1 = gate_strides[1], g_s2 = gate_strides[2], g_s3 = gate_strides[3];
        T g_pre[NQ];
        if (simd_lid < 8u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            const int qh = q_head_base + qi;
            g_pre[qi] = gate[int64_t(tok) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0 + jl) * g_s3];
          }
        }
        if (simd_lid == 0u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            outputs[0][qi * BN + int(simd_gid)] = max_score[qi];
            outputs[0][(NQ + qi) * BN + int(simd_gid)] = sum_exp_score[qi];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float fac_all[NQ], sum_all[NQ];
        _Pragma("clang loop unroll(full)")
        for (int qi = 0; qi < NQ; ++qi) {
          const float ms = outputs[0][qi * BN + int(simd_lid)];
          const float fac = metal::fast::exp(ms - simd_max(ms));
          fac_all[qi] = fac;
          sum_all[qi] = simd_sum(outputs[0][(NQ + qi) * BN + int(simd_lid)] * fac);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint col = FOLD_MODE >= 2 ? ((simd_gid + simd_lid) & 31u) : (simd_gid ^ simd_lid);
        const uint xw = simd_lid * uint(BD) + col;
        const uint xr = simd_gid * uint(BD) + col;
        #pragma clang loop unroll(full)
        for (int qi = 0; qi < NQ; ++qi) {
          const float fac = fac_all[qi], total_sum = sum_all[qi];
          float acc = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int c0 = 0; c0 < 8; c0 += RB) {
            if constexpr (FOLD_MODE != 0) {
              // Consecutive chunks transpose in opposite directions. A thread
              // overwrites only its previous read address. Both mappings are
              // one-to-one, so only the publication barrier is required.
              static_assert(RB == 4, "The folded transpose uses four components");
              const uint dst = c0 == 0 ? xw : xr;
              const uint src = c0 == 0 ? xr : xw;
              _Pragma("clang loop unroll(full)")
              for (int b = 0; b < 4; ++b) outputs[b][dst] = o[qi][c0+b];
              threadgroup_barrier(mem_flags::mem_threadgroup);
              // Each lane needs only component (lane mod 4). Follow the usual
              // XOR butterfly, sharing exchanges across the four reductions.
              const bool odd = (simd_lid & 1u) != 0u;
              const bool high = (simd_lid & 2u) != 0u;
              const float2 evens = float2(outputs[0][src], outputs[2][src]) * fac;
              const float2 odds = float2(outputs[1][src], outputs[3][src]) * fac;
              const float2 half_sums = (odd ? odds : evens)
                + simd_shuffle_xor(odd ? evens : odds, ushort(1));
              float val4 = (high ? half_sums.y : half_sums.x)
                + simd_shuffle_xor(high ? half_sums.x : half_sums.y, ushort(2));
              _Pragma("clang loop unroll(full)")
              for (int bit = 4; bit < 32; bit *= 2)
                val4 = val4 + simd_shuffle_xor(val4, ushort(bit));
              if ((jl & 4) == c0) acc = val4;
            } else {
              if (qi > 0 || c0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
              _Pragma("clang loop unroll(full)") for (int b = 0; b < RB; ++b) outputs[b][xw] = o[qi][c0 + b];
              threadgroup_barrier(mem_flags::mem_threadgroup);
              _Pragma("clang loop unroll(full)")
              for (int b = 0; b < RB; ++b) {
                const float total = simd_sum(outputs[b][xr] * fac);
                acc = jl == (c0 + b) ? total : acc;
              }
            }
          }
          const float val = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
          if (simd_lid < 8u) {
            const int qh = q_head_base + qi;
            const size_t o_base = (size_t(tok) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
            PagedDirectSigmoid sig;
            out[o_base + size_t(jl)] = static_cast<T>(val) * sig(g_pre[qi]);
          }
        }
        """

    // Match the existing eight-term FP32 fragment probe before attempting paged QK.
    private static let checkDot = MLXFast.metalKernel(
        name: "cbv2_sdpa_fragment_order", inputNames: ["seed"], outputNames: ["diff"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint r = ((lane/4)&4)+((lane/2)%4);
            const uint c = ((lane/4)&2)*2+(lane%2)*2;
            const uint g = thread_position_in_grid.x/32u;
            const uint v = g + seed[0];
            using Mat = simdgroup_matrix<float,8,8>;
            Mat A, B, D;
            for (uint t=0; t<2; ++t) {
                A.thread_elements()[t] = qk_probe_x(v,r,c+t);
                B.thread_elements()[t] = qk_probe_w(v,r,c+t);
            }
            simdgroup_multiply_accumulate(D,A,B,make_filled_simdgroup_matrix<float,8,8>(0.0f));
            uint bad = 0;
            for (uint t=0; t<2; ++t) {
                float expected = 0;
                for (uint h=0; h<8; ++h)
                    expected += qk_probe_x(v,r,h) * qk_probe_w(v,h,c+t);
                bad |= as_type<uint>(expected) ^ as_type<uint>(D.thread_elements()[t]);
            }
            diff[thread_position_in_grid.x] = bad;
            """, header: """
            #include <metal_simdgroup_matrix>
            using namespace metal;
            inline uint qk_probe_bits(uint u) {
                u ^= u >> 16;
                u *= 0x85ebca6bu;
                u ^= u >> 13;
                return u;
            }
            inline float qk_probe_x(uint v, uint i, uint h) {
                if (v < 64) {
                    if (h == v / 8) return 67108864.0f;
                    if (h == v % 8) return -67108864.0f;
                    return h == i ? 1.0f : 0.0f;
                }
                const uint b = qk_probe_bits(v*64u+i*8u+h);
                const uint e = 127u - ((b>>9) % (v%2 == 0 ? 13u : 93u));
                return as_type<float>((b & 0x807f0000u) | (e << 23));
            }
            inline float qk_probe_w(uint v, uint h, uint j) {
                if (v < 64) return 1.0f;
                return float(qk_probe_bits(v*467u+h*8u+j) & 255u);
            }
            """, ensureRowContiguous: true)

    private static func verifiedOrder() -> Bool {
        (try? withError { error -> Bool in
            let count = 8192 * 32
            let call = checkDot.prepare(
                template: [], grid: (count, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[count]], outputDTypes: [.uint32])
            guard let diffs = call([MLXArray([UInt32(0)])]).first else { return false }
            let any = diffs.max()
            try checkedEval(any)
            try error.check()
            return any.item(UInt32.self) == 0
        }) ?? false
    }

    private struct WidePlan {
        typealias Launch = MLXFast.MLXFastKernel.Launch
        let finish: Launch
        let pack: Launch?
        let dot: Launch?
        let values: SettledValues?

        init(_ finish: Launch, pack: Launch? = nil, dot: Launch? = nil, values: SettledValues? = nil) {
            self.finish = finish
            self.pack = pack
            self.dot = dot
            self.values = values
        }

        func callAsFunction(_ a: [MLXArray]) -> [MLXArray] {
            guard let pack, let dot else { return finish(a) }
            // Keep the previous page write as an explicit dependency of the first page read.
            guard a.count == 11, let p = pack([a[0], a[1], a[10]]).first,
                let s = dot([p, a[4], a[5], a[7], a[9]]).first
            else { return [] }
            var inputs = a
            // The gate's last launch beside `dot`, which does not read it, instead of ahead of `pack`.
            if let late = CBv2LateGate.current, late.gate === a[3], let gate = late.make([s]), gate.shape == a[3].shape { inputs[3] = gate }
            if let out = values?(inputs, scores: s) { return out }
            return finish(inputs + [s])
        }
    }

    // MARK: The value pass of a wide window on the matrix units, settled
    //
    // `finish` keeps, for each token, head and class g = key mod 32, a running sum o of the values: o f + v where the score is a new
    // maximum, o + f v where it is not, f the step's exp. It scales the 32 sums, adds them in a tree and divides by S, the same chain
    // over ones. Written out, the numerator is a sum of w(key) v(key), each w a product of the factors behind its key.
    //
    // The layout, the weights over S and the test behind the gate's factor are from `ed83fcf2` (ercumentyildirim).
    // Here one launch forms the same factors, the same S and each w; the matrix units add up w v in their own order; and an output
    // counts only if everything the two orders can lose leaves its bf16, times the gate, the same. The last launch repeats the original chain
    // for the rest.
    //
    // What the two can lose, in units of 2^-24 of w |v| (at most 177 of them to first order; the factors 1.01 cover the rest):
    //   the chain      2 for a key that enters as f v, 1 as v; 2 for each later new maximum, 1 for each later other key; 1 for the class's
    //                  scale, 5 for the tree
    //   the units      32 within a block of 32 keys, in any order; 1 for each block from the key's own on
    //   the weights    1 for each multiplication; 3 for 1 / S, its product and one to spare; 4 for the split, w / S = 2^-15 hi + 2^-27 lo
    //   the test       1 for joining hi and lo, 1 for t - e and t + e, 1 for what the sums of lo lose, 1 to spare
    // Where hi would be subnormal it is 0. lo then loses up to 2^-40, and 2^-41 where it is subnormal itself: 2^-15 of a unit for each key.
    // The bound takes the charges of eight keys together, times the largest |v| among them. A half times a bf16 is exact in FP32; the
    // units add in FP32 and round to nearest, which `unitsRoundToNearest` measures at load: without it none of this serves. t - e and
    // t + e are FP32 numbers around the original sum over S >= 1, so its rounded quotient lies between them, and rounding to bf16 is
    // monotone. A value of 2^64 or more leaves what it reaches open, so neither chain can overflow unseen.
    private struct SettledValues {
        struct Size { let steps: Int, turn, weights, product, finish: MLXFast.MLXFastKernel.Launch }
        let store: MLXFast.MLXFastKernel.Launch
        let sizes: [Size]

        /// nil: more keys than any of the sizes takes.
        func callAsFunction(_ a: [MLXArray], scores: MLXArray) -> [MLXArray]? {
            let steps = (a[5].size * pageSize + 31) / 32
            guard let z = sizes.first(where: { $0.steps >= steps }) else { return nil }
            // Neither reads the scores: they run beside `dot`, and the weights come behind all of them.
            let turned = z.turn([a[2], a[4], a[5], a[7], a[8], a[9]])
            let stored = store([a[1], a[2], a[4], a[5], a[7], a[8], a[9]])
            guard turned.count == 2, stored.count == 1 else { return [] }
            let w = z.weights([depends(input: scores, dependencies: [a[3]] + turned + stored), a[7]])
            guard w.count == 3 else { return [] }
            let first = z.product([w[0], w[1]] + turned + [a[7], a[3]])
            guard first.count == 2 else { return [] }
            return z.finish(first + [scores, w[2], turned[0], a[7], a[3], stored[0], a[6]])
        }
    }

    /// At 104 and 128 rows, if every check below is bit-exact and it beats the plan picked before in a chain.
    /// `DARKBLOOM_QWEN4_SDPA_SETTLED_VALUES=0`: not built; `force`: without that race.
    private static let settledMode: String =
        (ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_SETTLED_VALUES"] ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    private static let settledWidths: Set<Int> = ["0", "false", "off", "no"].contains(settledMode) ? [] : [104, 128]
    private static let settledProductTilesEnabled: Bool = {
        let r = (ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_SETTLED_PRODUCT_TILES"] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(r)
    }()

    /// Load only: whether the units round each addition of the value product to nearest. The bound charges 2^-24 of the sum for each of a
    /// block's 32 additions, which holds then in any order; units that cut off could lose twice that. This measures it, on the same tile and types.
    /// Even tiles: two inputs other than 0, so one rounding in any order, and the result has to be the exact sum to nearest. Odd tiles: one
    /// large input and 31 near half a spacing of it, all of one sign, which have to stay inside the charge.
    private static let unitsRoundToNearest: Bool = (try? withError { fault -> Bool in
        let probe = MLXFast.metalKernel(
            name: "cbv2_sdpa_units_nearest", inputNames: ["hi", "vt"], outputNames: ["sums"],
            source: """
                const uint tile = threadgroup_position_in_grid.x;
                using E = dextents<int32_t, 2>;
                tensor<device half, E, tensor_inline> H(const_cast<device half*>(hi) + tile * 512u, E(32, 16));
                tensor<device bfloat, E, tensor_inline> V(const_cast<device bfloat*>(vt) + tile * 1024u, E(32, 32));
                constexpr auto values = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<values, execution_simdgroup> op;
                auto h = H.template slice<32, 16>(0, 0);
                auto v = V.template slice<32, 32>(0, 0);
                auto p = op.template get_destination_cooperative_tensor<decltype(h), decltype(v), float>();
                op.run(h, v, p);
                for (uint16_t i = 0; i < p.get_capacity(); ++i) {
                  const auto at = p.get_multidimensional_index(i);
                  sums[tile * 512u + uint(at[1]) * 32u + uint(at[0])] = p[i];
                }
                """, header: """
                #include <metal_tensor>
                #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
                using namespace metal;
                using namespace mpp::tensor_ops;

                """)
        let tiles = 48
        var state: UInt64 = 81
        func draw(_ n: Int) -> Int { state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407; return Int(state >> 40) % n }
        func sign() -> Double { draw(2) == 0 ? 1 : -1 }
        func two(_ e: Int) -> Double { Double(sign: .plus, exponent: e, significand: 1) }
        var x = [Double](repeating: 0, count: tiles * 512), y = [Double](repeating: 0, count: tiles * 1024)
        for t in 0 ..< tiles {
            let peak = draw(32), even = t % 2 == 0
            for r in 0 ..< 16 {
                let way = sign(), at = t * 512 + r * 32
                if even {
                    x[at + (peak + 1 + draw(31)) % 32] = sign() * (1 + Double(draw(1024)) / 1024) * two(-draw(11))
                } else {
                    let near = [1, 129.0 / 128, 255.0 / 256, 1.5][draw(4)] * two(-7)
                    for c in 0 ..< 32 { x[at + c] = way * near }
                }
                x[at + peak] = way * (1 + Double(draw(1024)) / 1024)
            }
            for d in 0 ..< 32 {
                let way = sign()
                for c in 0 ..< 32 {
                    y[t * 1024 + d * 32 + c] = way * (c == peak ? Double(128 + draw(128)) : even ? (1 + Double(draw(128)) / 128) * two(-6 - draw(8)) : two(-10))
                }
            }
        }
        let out = probe(
            [MLXArray(x.map { Float($0) }, [tiles * 16, 32]).asType(.float16), MLXArray(y.map { Float($0) }, [tiles * 32, 32]).asType(.bfloat16)],
            grid: (32 * tiles, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[tiles * 512]], outputDTypes: [.float32])
        guard out.count == 1 else { return false }
        try checkedEval(out)
        try fault.check()
        let got = out[0].asArray(Float.self)
        var away = 0
        for t in 0 ..< tiles {
            for r in 0 ..< 16 {
                for d in 0 ..< 32 {
                    var exact = 0.0, size = 0.0
                    for c in 0 ..< 32 {
                        let term = x[t * 512 + r * 32 + c] * y[t * 1024 + d * 32 + c]
                        exact += term; size += Swift.abs(term)
                    }
                    let sum = got[t * 512 + r * 32 + d]
                    if t % 2 == 0 {
                        guard sum == Float(exact) else { return false }
                        if Swift.abs(Double(sum)) > Swift.abs(exact) { away += 1 }  // here cutting off gives another number
                    } else {
                        guard Swift.abs(Double(sum) - exact) <= 31 * two(-24) * size else { return false }
                    }
                }
            }
        }
        return away > tiles * 512 / 8
    }) ?? false

    /// `allOpen`, for the load check: the last launch makes every output.
    private static func settledPlan(width: Int, allOpen: Bool = false, sgM: Int = 1, tiles: Int = 1) -> WidePlan {
        let plan = fragmentPlan(width: width), rows = 16 * width
        let store = settledStore.prepare(
            template: [("T", DType.bfloat16)], grid: (64 * width, 1, 1), threadGroup: (64, 1, 1),
            outputShapes: [[1]], outputDTypes: [.int32])
        let sizes = [20, 24, 32].map { steps -> SettledValues.Size in
            let keys = 32 * steps, common: [(String, any KernelTemplateArg)] = [("W", width), ("ST", steps)]
            let prodLaunch: MLXFast.MLXFastKernel.Launch
            if sgM == 1 && tiles == 1 {
                prodLaunch = settledProduct.prepare(
                    template: common + [("ALL_OPEN", allOpen)], grid: (64 * (width / 2), 4, 2), threadGroup: (64, 1, 1),
                    outputShapes: [[1, width, 16 * headDim], [rows, headDim / 4]], outputDTypes: [.bfloat16, .uint8])
            } else {
                let pairs = width / 2, stepM = sgM * tiles, groupsM = (pairs + stepM - 1) / stepM, tg = 64 * sgM
                prodLaunch = settledProductMulti.prepare(
                    template: common + [("ALL_OPEN", allOpen), ("SG_M", sgM), ("TILES", tiles)],
                    grid: (tg * groupsM, 4, 2), threadGroup: (tg, 1, 1),
                    outputShapes: [[1, width, 16 * headDim], [rows, headDim / 4]], outputDTypes: [.bfloat16, .uint8])
            }
            return SettledValues.Size(
                steps: steps,
                turn: settledTurn.prepare(
                    template: [("T", DType.bfloat16)] + common, grid: (keys, 8, 2), threadGroup: (32, 1, 1),
                    outputShapes: [[16, steps, 32, 32], [512, 4 * steps]], outputDTypes: [.bfloat16, .bfloat16]),
                weights: settledWeights.prepare(
                    template: common, grid: (32 * width, 16, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[rows / 16, steps, 2, 16, 32], [rows, 4 * steps], [rows]],
                    outputDTypes: [.float16, .bfloat16, .float32]),
                product: prodLaunch,
                finish: settledFinish.prepare(
                    template: [("T", DType.bfloat16)] + common, grid: (128 * width, 16, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[1, width, 16 * headDim], [1], [1]], outputDTypes: [.bfloat16, .int32, .int32]))
        }
        return WidePlan(plan.finish, pack: plan.pack, dot: plan.dot, values: SettledValues(store: store, sizes: sizes))
    }

    /// The window's new keys and values into the pages, as `finish` writes them.
    private static let settledStore = pageKernel(
        name: "cbv2_sdpa_settled_store", inputNames: ["k", "v", "segment", "table", "meta", "vbase", "previous"],
        outputNames: ["stored"],
        source: """
            const uint lane = thread_index_in_simdgroup, wt = threadgroup_position_in_grid.x, wh = simdgroup_index_in_threadgroup;
            const int pos = meta[1] + int(wt);
            const size_t dst = ((size_t(table[pos >> 4] - meta[3]) * 2 + wh) * 16 + size_t(pos & 15)) * 256 + lane * 8;
            paged_direct_copy8_to_seg<T>(segment + dst, k,
                int64_t(wh) * k_strides[1] + int64_t(wt) * k_strides[2] + int64_t(lane * 8u) * k_strides[3], k_strides[3]);
            paged_direct_copy8_to_seg<T>(segment + size_t(vbase[0]) + dst, v,
                int64_t(wh) * v_strides[1] + int64_t(wt) * v_strides[2] + int64_t(lane * 8u) * v_strides[3], v_strides[3]);
            if (thread_position_in_grid.x == 0) stored[0] = previous[0] + 1;
            """, header: kernelHeader)

    /// The values of all keys as the product reads them: for each 32 components the blocks of 32 keys, one behind the other, in a block
    /// component after component. And the largest size among eight neighbouring keys.
    private static let settledTurn = MLXFast.metalKernel(
        name: "cbv2_sdpa_settled_turn", inputNames: ["v", "segment", "table", "meta", "vbase", "previous"],
        outputNames: ["vt", "vmax"],
        source: """
            const uint g = thread_index_in_simdgroup, key = threadgroup_position_in_grid.x * 32u + g;
            const uint d0 = threadgroup_position_in_grid.y * 32u, kvh = threadgroup_position_in_grid.z, frontier = uint(meta[1]);
            const bool old = key < frontier, live = key < frontier + uint(W);
            const int64_t step = old ? 1 : v_strides[3];
            const device T* at = old
                ? segment + size_t(vbase[0]) + ((size_t(table[key / 16u] - meta[3]) * 2 + kvh) * 16 + (key & 15u)) * 256 + d0
                : v + int64_t(kvh) * v_strides[1] + int64_t(key - frontier) * v_strides[2] + int64_t(d0) * step;
            const bool whole = step == 1 && (reinterpret_cast<ulong>(at) & 15ul) == 0ul;
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 4u; ++i) {
              vec<T, 4> x[2] = {vec<T, 4>(0), vec<T, 4>(0)};
              if (live) {
                if (whole) {
                  const uint4 raw = *(const device uint4*)(at + 8u * i);
                  x[0] = as_type<vec<T, 4>>(raw.xy);
                  x[1] = as_type<vec<T, 4>>(raw.zw);
                } else {
                  _Pragma("clang loop unroll(full)")
                  for (uint c = 0; c < 8u; ++c) x[c / 4u][c & 3u] = at[int64_t(8u * i + c) * step];
                }
              }
              _Pragma("clang loop unroll(full)")
              for (uint c = 0; c < 8u; ++c) {
                const T y = x[c / 4u][c & 3u];
                const uint to = kvh * 256u + d0 + 8u * i + c;
                vt[((to >> 5u) * uint(ST) + key / 32u) * 1024u + (to & 31u) * 32u + g] = y;
                // From 2^64 on, and for NaN, the outputs it reaches stay open: neither chain can overflow below that.
                float m = fabs(float(y));
                m = m < 0x1p64f ? m : INFINITY;
                _Pragma("clang loop unroll(full)")
                for (ushort bit = 1; bit < 8; bit *= 2) m = max(m, simd_shuffle_xor(m, bit));
                if ((g & 7u) == 0u) vmax[to * uint(ST * 4) + key / 8u] = T(m);
              }
            }
            """, header: "using namespace metal;\n", ensureRowContiguous: false)

    /// A SIMD group for each token and head, a lane for each class: `finish`'s factors and S, then each key's weight from the last key back.
    private static let settledWeights = MLXFast.metalKernel(
        name: "cbv2_sdpa_settled_weights", inputNames: ["scores", "meta"], outputNames: ["parts", "charge", "sums"],
        source: """
            const uint g = thread_index_in_simdgroup, head = threadgroup_position_in_grid.y;
            const uint tok = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            const uint n = (uint(meta[1]) + tok + 32u - g) / 32u;      // this class's keys
            const uint row = (head / 8u) * uint(W * 8) + tok * 8u + (head & 7u);
            const device float* sr = scores + ((head / 2u) * uint(W) + tok) * 2048u + (head & 1u) + 2u * g;
            float sc[ST], f[ST];      // f: the factor, with its sign set where the score is a new maximum
            float ms = -metal::numeric_limits<float>::max(), ses = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(ST); ++j) sc[j] = sr[64u * j];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(ST); ++j) {
              const bool live = j < n, higher = sc[j] > ms;
              const float x = metal::fast::exp(-metal::abs(ms - sc[j]));
              const float over = ses * x + 1.0f, under = ses + x;
              ms = select(ms, max(ms, sc[j]), live);
              ses = select(ses, select(under, over, higher), live);
              f[j] = select(x, -x, higher);
            }
            const float fac = metal::fast::exp(ms - simd_max(ms));
            const float all = simd_sum(ses * fac);
            if (g == 0u) sums[row] = all;
            // What stands behind the key, over S, and the charges: 6 = 1 + 5, 44 = 32 + 1 + 4 + 4 + 3.
            float p = fac * metal::precise::divide(1.0f, all), chain = 6.0f, own = 44.0f;
            _Pragma("clang loop unroll(full)")
            for (int j = ST - 1; j >= 0; --j) {
              const bool live = uint(j) < n, higher = signbit(f[j]);
              const float px = p * metal::abs(f[j]);
              const float w = select(0.0f, select(px, p, higher), live);
              float c = w * (select(2.0f, 1.0f, higher) + chain + own + float(ST - j)) + 0x1p-15f;
              p = select(p, px, live && higher);
              chain += select(0.0f, select(1.0f, 2.0f, higher), live);
              own += select(0.0f, 1.0f, live && higher);
              const float big = w * 0x1p15f;
              half h = half(big);
              h = select(h, 0.0h, h < 0x1p-14h);
              const uint at = ((row >> 4u) * uint(ST) + uint(j)) * 1024u + (row & 15u) * 32u + g;
              parts[at] = h;
              parts[at + 512u] = half((big - float(h)) * 0x1p12f);
              _Pragma("clang loop unroll(full)")
              for (ushort bit = 1; bit < 8; bit *= 2) c += simd_shuffle_xor(c, bit);
              if ((g & 7u) == 0u) charge[row * uint(ST * 4) + uint(j) * 4u + g / 8u] = bfloat(c * 1.01f);
            }
            """, header: "using namespace metal;\n")

    /// 2 tokens x 8 heads by 32 components for each SIMD group: the sums, the bound, and a bit for each output that stays open.
    private static let settledProduct = MLXFast.metalKernel(
        name: "cbv2_sdpa_settled_product", inputNames: ["parts", "charge", "vt", "vmax", "meta", "gate"],
        outputNames: ["first", "open"],
        source: """
            constexpr int PARTS = ST * 4;
            const uint m0 = threadgroup_position_in_grid.x * 16u, d0 = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 32u;
            const uint kvh = threadgroup_position_in_grid.z, r0 = kvh * uint(W * 8) + m0, c0 = kvh * 256u + d0;
            using E = dextents<int32_t, 2>;
            using Rows = tensor<device half, extents<int32_t, 32, 16>, tensor_inline>;
            using Values = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>;
            device half* rows = const_cast<device half*>(parts) + (r0 >> 4u) * uint(ST) * 1024u;
            device bfloat* cols = const_cast<device bfloat*>(vt) + (c0 >> 5u) * uint(ST) * 1024u;
            tensor<device bfloat, E, tensor_inline> C(const_cast<device bfloat*>(charge) + r0 * uint(PARTS), E(PARTS, 16));
            tensor<device bfloat, E, tensor_inline> M(const_cast<device bfloat*>(vmax) + c0 * uint(PARTS), E(PARTS, 32));
            constexpr auto values = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
            constexpr auto bounds = matmul2d_descriptor(16, 32, PARTS, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<values, execution_simdgroup> op;
            matmul2d<bounds, execution_simdgroup> bop;
            auto p = op.template get_destination_cooperative_tensor<Rows, Values, float>();
            float a[16], b[16];
            #define EACH _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < 16; ++i)
            EACH { a[i] = 0.0f; b[i] = 0.0f; }
            // Up to the last key the later of the two tokens sees.
            const uint blocks = min((uint(meta[1]) + m0 / 8u + 33u) / 32u, uint(ST));
            _Pragma("clang loop unroll(disable)")
            for (uint k = 0; k < blocks; ++k) {
              Rows high(rows + k * 1024u, extents<int32_t, 32, 16>()), low(rows + k * 1024u + 512u, extents<int32_t, 32, 16>());
              Values v(cols + k * 1024u, extents<int32_t, 32, 32>());
              op.run(high, v, p);
              EACH a[i] += p[i];
              op.run(low, v, p);
              EACH b[i] += p[i];
            }
            auto q0 = C.template slice<PARTS, 16>(0, 0);
            auto x0 = M.template slice<PARTS, 32>(0, 0);
            auto pb = bop.template get_destination_cooperative_tensor<decltype(q0), decltype(x0), float>();
            bop.run(q0, x0, pb);
            const bool fits = p.get_capacity() == 16 && pb.get_capacity() == 16;
            _Pragma("clang loop unroll(full)")
            for (uint16_t c = 0; c < 4; ++c) {
              const auto at = p.get_multidimensional_index(uint16_t(4 * c));
              const uint d = d0 + uint(at[0]), row = m0 + uint(at[1]), tok = row / 8u, head = kvh * 8u + (row & 7u);
              uint marks = 0u;
              _Pragma("clang loop unroll(full)")
              for (uint16_t j = 0, i = 4 * c; j < 4; ++j, ++i) {
                const auto x = p.get_multidimensional_index(i), z = pb.get_multidimensional_index(i);
                // The two products must place their results alike; if not, everything is open.
                const bool alike = fits && x[0] == at[0] + j && x[1] == at[1] && z[0] == x[0] && z[1] == x[1];
                const float t = a[i] * 0x1p-15f + b[i] * 0x1p-27f, e = pb[i] * (0x1p-24f * 1.01f) + 0x1p-100f;
                // Rounding to bf16 and the gate's factor, which is not negative, are monotone: what is the same at both ends is so between them.
                PagedDirectSigmoid sig;
                const bfloat g = sig(gate[int64_t(tok) * gate_strides[1] + int64_t(head) * gate_strides[2] + int64_t(d + j) * gate_strides[3]]);
                const bfloat from = bfloat(t - e) * g, to = bfloat(t + e) * g;
                if (ALL_OPEN || !alike || as_type<ushort>(from) != as_type<ushort>(to) || !(e < INFINITY)) marks |= 1u << j;
                first[(tok * 16u + head) * 256u + d + j] = from;
              }
              open[(tok * 16u + head) * 64u + d / 4u] = uchar(marks);
            }
            """, header: """
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using namespace metal;
            using namespace mpp::tensor_ops;

            """ + kernelHeader, ensureRowContiguous: false)

    /// 2D SG_M x 2 threadgroup sharing + TILES in-register V reuse: reads vt once across TILES token pairs and shares vt across SG_M SIMD groups in L1.
    private static let settledProductMulti = MLXFast.metalKernel(
        name: "cbv2_sdpa_settled_product_multi", inputNames: ["parts", "charge", "vt", "vmax", "meta", "gate"],
        outputNames: ["first", "open"],
        source: """
            constexpr int PARTS = ST * 4;
            const uint sid = simdgroup_index_in_threadgroup, sid_d = sid & 1u, sid_m = sid >> 1u;
            const uint mPair0 = (threadgroup_position_in_grid.x * uint(SG_M) + sid_m) * uint(TILES);
            const uint pairs = uint(W / 2);
            if (mPair0 >= pairs) return;
            const uint d0 = (threadgroup_position_in_grid.y * 2u + sid_d) * 32u;
            const uint kvh = threadgroup_position_in_grid.z, c0 = kvh * 256u + d0;
            using E = dextents<int32_t, 2>;
            using Rows = tensor<device half, extents<int32_t, 32, 16>, tensor_inline>;
            using Values = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>;
            device bfloat* cols = const_cast<device bfloat*>(vt) + (c0 >> 5u) * uint(ST) * 1024u;
            tensor<device bfloat, E, tensor_inline> M(const_cast<device bfloat*>(vmax) + c0 * uint(PARTS), E(PARTS, 32));
            constexpr auto values = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
            constexpr auto bounds = matmul2d_descriptor(16, 32, PARTS, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<values, execution_simdgroup> op;
            matmul2d<bounds, execution_simdgroup> bop;
            auto p = op.template get_destination_cooperative_tensor<Rows, Values, float>();
            float a[TILES][16], b[TILES][16];
            uint blocks_t[TILES], maxBlocks = 0u;
            #define EACH _Pragma("clang loop unroll(full)") for (uint16_t i = 0; i < 16; ++i)
            _Pragma("clang loop unroll(full)")
            for (uint t = 0; t < uint(TILES); ++t) {
              EACH { a[t][i] = 0.0f; b[t][i] = 0.0f; }
              const uint mp = mPair0 + t;
              const uint bt = mp < pairs ? min((uint(meta[1]) + mp * 2u + 33u) / 32u, uint(ST)) : 0u;
              blocks_t[t] = bt;
              maxBlocks = max(maxBlocks, bt);
            }
            _Pragma("clang loop unroll(disable)")
            for (uint k = 0; k < maxBlocks; ++k) {
              Values v(cols + k * 1024u, extents<int32_t, 32, 32>());
              _Pragma("clang loop unroll(full)")
              for (uint t = 0; t < uint(TILES); ++t) {
                if (k < blocks_t[t]) {
                  const uint r0 = kvh * uint(W * 8) + (mPair0 + t) * 16u;
                  device half* rows = const_cast<device half*>(parts) + (r0 >> 4u) * uint(ST) * 1024u;
                  Rows high(rows + k * 1024u, extents<int32_t, 32, 16>()), low(rows + k * 1024u + 512u, extents<int32_t, 32, 16>());
                  op.run(high, v, p);
                  EACH a[t][i] += p[i];
                  op.run(low, v, p);
                  EACH b[t][i] += p[i];
                }
              }
            }
            auto x0 = M.template slice<PARTS, 32>(0, 0);
            _Pragma("clang loop unroll(full)")
            for (uint t = 0; t < uint(TILES); ++t) {
              const uint mp = mPair0 + t;
              if (mp >= pairs) continue;
              const uint m0 = mp * 16u, r0 = kvh * uint(W * 8) + m0;
              tensor<device bfloat, E, tensor_inline> C(const_cast<device bfloat*>(charge) + r0 * uint(PARTS), E(PARTS, 16));
              auto q0 = C.template slice<PARTS, 16>(0, 0);
              auto pb = bop.template get_destination_cooperative_tensor<decltype(q0), decltype(x0), float>();
              bop.run(q0, x0, pb);
              const bool fits = p.get_capacity() == 16 && pb.get_capacity() == 16;
              _Pragma("clang loop unroll(full)")
              for (uint16_t c = 0; c < 4; ++c) {
                const auto at = p.get_multidimensional_index(uint16_t(4 * c));
                const uint d = d0 + uint(at[0]), row = m0 + uint(at[1]), tok = row / 8u, head = kvh * 8u + (row & 7u);
                uint marks = 0u;
                _Pragma("clang loop unroll(full)")
                for (uint16_t j = 0, i = 4 * c; j < 4; ++j, ++i) {
                  const auto x = p.get_multidimensional_index(i), z = pb.get_multidimensional_index(i);
                  const bool alike = fits && x[0] == at[0] + j && x[1] == at[1] && z[0] == x[0] && z[1] == x[1];
                  const float val = a[t][i] * 0x1p-15f + b[t][i] * 0x1p-27f, e = pb[i] * (0x1p-24f * 1.01f) + 0x1p-100f;
                  PagedDirectSigmoid sig;
                  const bfloat g = sig(gate[int64_t(tok) * gate_strides[1] + int64_t(head) * gate_strides[2] + int64_t(d + j) * gate_strides[3]]);
                  const bfloat from = bfloat(val - e) * g, to = bfloat(val + e) * g;
                  if (ALL_OPEN || !alike || as_type<ushort>(from) != as_type<ushort>(to) || !(e < INFINITY)) marks |= 1u << j;
                  first[(tok * 16u + head) * 256u + d + j] = from;
                }
                open[(tok * 16u + head) * 64u + d / 4u] = uchar(marks);
              }
            }
            """, header: """
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using namespace metal;
            using namespace mpp::tensor_ops;

            """ + kernelHeader, ensureRowContiguous: false)

    /// Four SIMD groups for each token and head, 64 components each: closed outputs are copied, open ones made by `finish`'s chain and tree.
    private static let settledFinish = MLXFast.metalKernel(
        name: "cbv2_sdpa_settled_finish",
        inputNames: ["first", "open", "scores", "sums", "vt", "meta", "gate", "stored", "offsets"],
        outputNames: ["out", "fence", "next_offsets"],
        source: """
            const uint g = thread_index_in_simdgroup, tok = threadgroup_position_in_grid.x, head = threadgroup_position_in_grid.y;
            const uint w0 = simdgroup_index_in_threadgroup * 4u, base = (tok * 16u + head) * 256u, kvh = head / 8u;
            if (all(thread_position_in_grid == 0)) {
              fence[0] = stored[0];
              next_offsets[0] = offsets[0] + W;
            }
            const uint4 marks = ((const device uint4*)(open + base / 4u))[simdgroup_index_in_threadgroup];      // 4 bits in a byte for each four
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 2u; ++i) {
              const uint d = w0 * 16u + 32u * i + g, bit = ((g & 15u) / 4u) * 8u + (g & 3u);
              if (((marks[2u * i + g / 16u] >> bit) & 1u) == 0u) out[base + d] = first[base + d];
            }
            if (!any(marks != 0u)) return;
            const uint n = (uint(meta[1]) + tok + 32u - g) / 32u;
            const device float* sr = scores + ((head / 2u) * uint(W) + tok) * 2048u + (head & 1u) + 2u * g;
            float ms = -metal::numeric_limits<float>::max(), f[ST], sc[ST];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(ST); ++j) sc[j] = sr[64u * j];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < uint(ST); ++j) {
              const float x = metal::fast::exp(-metal::abs(ms - sc[j]));
              f[j] = select(x, -x, sc[j] > ms);
              ms = select(ms, max(ms, sc[j]), j < n);
            }
            const float fac = metal::fast::exp(ms - simd_max(ms)), total_sum = sums[kvh * uint(W * 8) + tok * 8u + (head & 7u)];
            _Pragma("clang loop unroll(disable)")
            for (uint i = 0; i < 4u; ++i) {
              uint m = marks[i];
              while (m != 0u) {
                const uint t = ctz(m), d = (w0 + i) * 16u + (t >> 3u) * 4u + (t & 7u);
                m &= m - 1u;
                const device T* vp = vt + (kvh * 8u + (d >> 5u)) * uint(ST) * 1024u + (d & 31u) * 32u + g;
                T v[ST];
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < uint(ST); ++j) v[j] = vp[1024u * j];
                float o = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < uint(ST); ++j) {
                  const float x = float(v[j]), over = o * metal::abs(f[j]) + x;
                  float under;
                  {
                    #pragma clang fp contract(off)
                    under = o + f[j] * x;
                  }
                  o = select(o, select(under, over, signbit(f[j])), j < n);
                }
                float acc;
                {
                  #pragma clang fp contract(off)
                  acc = fac * o;
                }
                _Pragma("clang loop unroll(full)")
                for (ushort bit = 1; bit < 32; bit *= 2) acc += simd_shuffle_xor(acc, bit);
                if (g == 0u) {
                  const float val = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
                  PagedDirectSigmoid sig;
                  out[base + d] = static_cast<T>(val)
                      * sig(gate[int64_t(tok) * gate_strides[1] + int64_t(head) * gate_strides[2] + int64_t(d) * gate_strides[3]]);
                }
              }
            }
            """, header: "using namespace metal;\n" + kernelHeader, ensureRowContiguous: false)

    private static let fragmentPack = MLXFast.metalKernel(
        name: "cbv2_sdpa_fragment_pack", inputNames: ["q", "k", "scale"], outputNames: ["packed"],
        source: """
            // Layout matches the two B elements owned by this lane.
            const uint lane = thread_index_in_simdgroup;
            const uint i = simdgroup_index_in_threadgroup + threadgroup_position_in_grid.x * 4u;
            const uint tok = threadgroup_position_in_grid.y, hg = threadgroup_position_in_grid.z;
            const uint row = ((lane / 4u) & 4u) + ((lane / 2u) % 4u);
            const uint col = ((lane / 4u) & 2u) * 2u + (lane % 2u) * 2u;
            const device T* qp = q + (hg * 8u + col) * q_strides[1] + tok * q_strides[2]
                + (8u * i + row) * q_strides[3];
            float2 x = float2(qp[0], qp[q_strides[1]]) * scale[0];
            // Copy the new keys once so the hot dot loop can always load adjacent pairs.
            if (i < 4u) {
              const uint j = i * 32u + lane;
              const device T* kp = k + hg * k_strides[1] + tok * k_strides[2] + 2u * j * k_strides[3];
              packed[2048u * W + (hg * W + tok) * 128u + j] = as_type<uint>(bfloat2(kp[0], kp[k_strides[3]]));
            }
            packed[((hg * W + tok) * 32u + i) * 32u + lane] = as_type<uint>(bfloat2(x));
            """, header: "using namespace metal;\n", ensureRowContiguous: false)

    private static let fragmentDot = MLXFast.metalKernel(
        name: "cbv2_sdpa_fragment_dot",
        inputNames: ["packed", "segment", "table", "meta", "previous"], outputNames: ["scores"],
        source: """
            // Each SIMD group covers eight causal keys by the eight heads sharing K.
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const uint tok = threadgroup_position_in_grid.y, hg = threadgroup_position_in_grid.z;
            const uint frontier = meta[1], end = frontier + tok + 1u;
            const uint base = (threadgroup_position_in_grid.x * 4u + sg) * 8u;
            if (base >= end) return;
            const uint row = ((lane / 4u) & 4u) + ((lane / 2u) % 4u);
            const uint col = ((lane / 4u) & 2u) * 2u + (lane % 2u) * 2u;
            const uint key = base + row;
            // Keep all lanes active on the final tile. PV ignores the padding.
            const uint pos = min(key, end - 1u);
            const device T* ptr;
            if (pos < frontier) {
              ptr = segment + (table[pos / 16u] - meta[3]) * 8192u + hg * 4096u + (pos % 16u) * 256u;
            } else {
              ptr = (const device T*)(packed + 2048u * W + (hg * W + pos - frontier) * 128u);
            }
            using Mat = simdgroup_matrix<float, 8, 8>;
            float2 parts[32];
            _Pragma("clang loop unroll(full)")
            for (uint i = 0; i < 32; ++i) {
              const uint d = i * 8u + col;
              Mat A, B, D;
              float2 x = float2(as_type<bfloat2>(ushort2(*((const device packed_ushort2*)(ptr + d)))));
              A.thread_elements()[0] = x.x;
              A.thread_elements()[1] = x.y;
              float2 y = float2(as_type<bfloat2>(packed[((hg * W + tok) * 32u + i) * 32u + lane]));
              B.thread_elements()[0] = y.x;
              B.thread_elements()[1] = y.y;
              simdgroup_multiply_accumulate(D, A, B, make_filled_simdgroup_matrix<float, 8, 8>(0.0f));
              parts[i] = float2(D.thread_elements()[0], D.thread_elements()[1]);
            }
            // Match the adjacent-pair tree used by the twin kernel. Never accumulate across K8 tiles.
            float2 x[8];
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 8; ++j) {
              x[j] = (parts[4*j] + parts[4*j+1]) + (parts[4*j+2] + parts[4*j+3]);
            }
            float2 pair = ((x[0]+x[1]) + (x[2]+x[3])) + ((x[4]+x[5]) + (x[6]+x[7]));
            ((device float2*)scores)[((hg * 4u + col / 2u) * W + tok) * 1024u + key] = pair;
            """, header: "#include <metal_simdgroup_matrix>\nusing namespace metal;\n",
        ensureRowContiguous: false)

    private static func fragmentPlan(width: Int) -> WidePlan {
        let pack = fragmentPack.prepare(
            template: [("T", DType.bfloat16), ("W", width)],
            grid: (1024, width, 2), threadGroup: (128, 1, 1),
            outputShapes: [[width * 2304]], outputDTypes: [.uint32])
        let dot = fragmentDot.prepare(
            template: [("T", DType.bfloat16), ("W", width)],
            grid: (4096, width, 2), threadGroup: (128, 1, 1),
            outputShapes: [[width * 16 * 1024]], outputDTypes: [.float32])
        // With the token on grid X and the head pair on Y, a token's groups launch together.
        let flat = pvTokenFirst ? fragmentPVTokenFirst : nil
        let finish = (flat ?? fragmentPV).prepare(
            template: [("T", DType.bfloat16), ("W", width), ("KVH", 2), ("HQ", 16), ("GQA", 8)],
            grid: flat != nil ? (512 * width, 8, 1) : (512 * 8, width, 1), threadGroup: (512, 1, 1),
            outputShapes: [[1, width, 16 * headDim], [1], [1]],
            outputDTypes: [.bfloat16, .int32, .int32])
        return WidePlan(finish, pack: pack, dot: dot)
    }

    /// `DARKBLOOM_QWEN4_SDPA_PV_TOKEN_FIRST=0`: the fragment plan's value pass keeps the head
    /// pair on grid X. Otherwise the same threadgroups with the axes swapped; every thread does the
    /// same work in the same order. The plan still passes `verifyAll` and its race.
    private static let pvTokenFirst =
        ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_PV_TOKEN_FIRST"] != "0"

    /// The fragment value pass's header. `DARKBLOOM_QWEN4_SDPA_PV_ABS_DELTA=0` (Mahmoud514's
    /// e0bd71da exponent off): the select-then-subtract exponent of the other forms again.
    private static let fragmentHeader = fastHeader + "\n#define CBV2_QK_FRAGMENTS 1\n"
        + (ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_PV_ABS_DELTA"] == "0"
            ? "#define CBV2_PV_SELECT_DELTA 1\n" : "")

    private static let fragmentPVTokenFirst: MLXFast.MLXFastKernel? = {
        let hx = "const int hg_idx = int(threadgroup_position_in_grid.x);"
        let ty = "const int tok = int(threadgroup_position_in_grid.y);"
        guard wideTwinSource.components(separatedBy: hx).count == 2,
            wideTwinSource.components(separatedBy: ty).count == 2
        else { return nil }
        let source = wideTwinSource
            .replacingOccurrences(of: hx, with: "const int hg_idx = int(threadgroup_position_in_grid.y);")
            .replacingOccurrences(of: ty, with: "const int tok = int(threadgroup_position_in_grid.x);")
        return pageKernel(
            name: "cbv2_paged_verify_sdpa_fragment_pv_token_first",
            inputNames: wideInputNames + ["scores"],
            outputNames: ["out", "fence", "next_offsets"],
            source: source, header: fragmentHeader)
    }()

    // Two adjacent 8-element lanes per thread, two independent keys per
    // SIMD group. Keep the original online order and the 32-key reduction.
    private static let wideTwinKernel = pageKernel(
        name: "cbv2_paged_verify_sdpa_wide_twin",
        inputNames: wideInputNames,
        outputNames: ["out", "fence", "next_offsets"],
        source: wideTwinSource, header: fastHeader)

    private static let fragmentPV = pageKernel(
        name: "cbv2_paged_verify_sdpa_fragment_pv",
        inputNames: wideInputNames + ["scores"],
        outputNames: ["out", "fence", "next_offsets"],
        source: wideTwinSource, header: fragmentHeader)

    private static let wideTwinSource = """
        constexpr int BN = 32, BD = 16, D = 256, S = 16, NQ = 2, RB = 4;
        // Each value exchange uses all four floats at a single address.
        // Separate maxima and denominators keep that array free while
        // other groups still read the normalization statistics.
        threadgroup float4 outputs[BN * BD];
        threadgroup float stats[2 * NQ * BN];
        const int hg_idx = int(threadgroup_position_in_grid.x);
        const int tok = int(threadgroup_position_in_grid.y);
        const uint lin = thread_index_in_threadgroup;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;
        const int pk = 2 * int(simd_gid) + 32 * int(simd_lid);
        const int page_raw = (pk < table_shape[0] * 16) ? table[pk >> 4] : 0;
        const int frontier = meta[1], bound0 = meta[3];
        const size_t v_offset = size_t(vbase[0]);
        if (hg_idx == 0) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          if (lin < uint(KVH*32)) {
            const int vec_d = int(lin & 31u), wh = int(lin >> 5), wt = tok;
            const int pos = frontier + wt, wpage = table[pos >> 4] - bound0, wslot = pos & 15;
            const size_t dst = (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D + size_t(vec_d) * 8;
            paged_direct_copy8_to_seg<T>(segment + dst, k,
                int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3, k_s3);
            paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v,
                int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3, v_s3);
          }
          if (lin == 0u && tok == 0) {
            fence[0] = previous[0] + 1;
            next_offsets[0] = offsets[0] + W;
          }
        }
        const int q_head_base = hg_idx * NQ, kv_head_idx = q_head_base / GQA;
        // Pair adjacent eight-component lanes. Each 16-lane half owns a key.
        // Consecutive even / odd keys are in the same page (S = 16).
        const int my_page = page_raw - bound0;
        const int col_lane = int(simd_lid) >> 1, half_key = int(simd_lid) & 1;
        const int d0 = col_lane * 16, base_key = 2 * int(simd_gid);
        const float q_scale = scale[0];
        float o[NQ][16], max_score[NQ], sum_exp_score[NQ];
        uint4 qpk[NQ][2];
        auto load8 = [&](const device T* p, int64_t step) {
          if (step == 1 && (reinterpret_cast<ulong>(p) & 15ul) == 0ul)
            return *((const device uint4*)p);
          vec<T, 4> lo, hi;
          _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) {
            lo[j] = p[int64_t(j) * step];
            hi[j] = p[int64_t(j + 4) * step];
          }
          return uint4(as_type<uint2>(lo), as_type<uint2>(hi));
        };
        _Pragma("clang loop unroll(full)")
        for (int qi = 0; qi < NQ; ++qi) {
          const int64_t qb = int64_t(q_head_base + qi) * q_strides[1] + int64_t(tok) * q_strides[2]
            + int64_t(d0) * q_strides[3];
          _Pragma("clang loop unroll(full)")
          for (int h = 0; h < 2; ++h) {
            uint4 raw = load8(q + qb + (h * 8) * q_strides[3], q_strides[3]);
            // Reuse the two packed query fragments for every visible page.
            const float4 lo = q_scale * float4(as_type<vec<T, 4>>(raw.xy));
            const float4 hi = q_scale * float4(as_type<vec<T, 4>>(raw.zw));
            qpk[qi][h] = uint4(as_type<uint2>(vec<T, 4>(lo)), as_type<uint2>(vec<T, 4>(hi)));
          }
          _Pragma("clang loop unroll(full)") for (int j = 0; j < 16; ++j) o[qi][j] = 0.0f;
          max_score[qi] = -metal::numeric_limits<float>::max();
          sum_exp_score[qi] = 0.0f;
        }
        #ifdef CBV2_QK_FRAGMENTS
        const device float2* sr = (const device float2*)scores + (hg_idx * W + tok) * 1024;
        auto visit = [&](float2 sc, uint4 v0, uint4 v1) {
          float buf[16];
        #else
        auto visit = [&](uint4 k0, uint4 k1, uint4 v0, uint4 v1) {
          float buf[16], sc[NQ];
          paged_direct_unpack8<T>(k0, buf);
          paged_direct_unpack8<T>(k1, buf+8);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            float parts[2];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; ++h) {
              float s = 0.0f;
              float q8[8];
              paged_direct_unpack8<T>(qpk[qi][h], q8);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) s += q8[j] * buf[8 * h + j];
              parts[h] = s;
            }
            sc[qi] = parts[0] + parts[1];
          }
          // Offsets 2..16 stay in the same key. Adjacent logical lanes
          // own different heads until the final exchange.
          {
            const bool odd = (col_lane & 1) != 0;
            float x = (odd ? sc[1] : sc[0]) + simd_shuffle_xor(odd ? sc[0] : sc[1], ushort(2));
            _Pragma("clang loop unroll(full)")
            for (int bit = 2; bit < 16; bit *= 2) x += simd_shuffle_xor(x, ushort(2 * bit));
            const float other = simd_shuffle_xor(x, ushort(2));
            sc[0] = odd ? other : x; sc[1] = odd ? x : other;
          }
        #endif
          paged_direct_unpack8<T>(v0, buf);
          paged_direct_unpack8<T>(v1, buf+8);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            float nm = max(max_score[qi], sc[qi]);
            // The maximum has weight exp(0) = 1. Only scale the smaller term.
            const bool higher = sc[qi] > max_score[qi];
        #if defined(CBV2_QK_FRAGMENTS) && !defined(CBV2_PV_SELECT_DELTA)
            // For finite scores the smaller minus the larger is the
            // negative magnitude of their difference. This lets exp
            // start independently of the update of the running maximum.
            const float delta = -metal::abs(max_score[qi] - sc[qi]);
        #else
            const float delta = (higher ? max_score[qi] : sc[qi]) - nm;
        #endif
            const float f = metal::fast::exp(delta);
            max_score[qi] = nm;
            if (higher) {
              sum_exp_score[qi] = sum_exp_score[qi] * f + 1.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 16; ++j) o[qi][j] = o[qi][j] * f + buf[j];
            } else {
              sum_exp_score[qi] += f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 16; ++j) {
        #pragma clang fp contract(off)
                o[qi][j] = o[qi][j] + f * buf[j];
              }
            }
          }
        };
        const device T* kbase = segment + size_t(kv_head_idx * S * D + d0);
        const device T* vbase_p = kbase + v_offset;
        for (int base = base_key; base < frontier; base += BN) {
          const int page = simd_shuffle(my_page, ushort(base / BN));
          const int i = base + half_key;
          if (i < frontier) {
            const size_t off = size_t(uint(page) * uint(KVH * S * D)) + uint(i & 15) * uint(D);
        #ifndef CBV2_QK_FRAGMENTS
            const device uint4* kp = (const device uint4*)(kbase + off);
        #endif
            const device uint4* vp = (const device uint4*)(vbase_p + off);
        #ifdef CBV2_QK_FRAGMENTS
            visit(sr[i], vp[0], vp[1]);
        #else
            visit(kp[0], kp[1], vp[0], vp[1]);
        #endif
          }
        }
        const int g = base_key + half_key;
        for (int lt = (BN + g - (frontier & 31)) & 31; lt <= tok; lt += BN) {
        #ifndef CBV2_QK_FRAGMENTS
          const auto kp = k + kv_head_idx * k_strides[1] + lt * k_strides[2] + d0 * k_strides[3];
        #endif
          const auto vp = v + kv_head_idx * v_strides[1] + lt * v_strides[2] + d0 * v_strides[3];
        #ifdef CBV2_QK_FRAGMENTS
          visit(sr[frontier + lt],
        #else
          visit(load8(kp,k_strides[3]),load8(kp+8*k_strides[3],k_strides[3]),
        #endif
                load8(vp,v_strides[3]),load8(vp+8*v_strides[3],v_strides[3]));
        }
        const int out_d0 = int(simd_gid) * 16, jl = int(simd_lid) & 15;
        const int64_t g_s1 = gate_strides[1], g_s2 = gate_strides[2], g_s3 = gate_strides[3];
        T g_pre[NQ];
        if (simd_lid < 16u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            const int qh = q_head_base + qi;
            g_pre[qi] = gate[int64_t(tok) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0 + jl) * g_s3];
          }
        }
        if (col_lane == 0) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            stats[qi * BN + g] = max_score[qi];
            stats[(NQ + qi) * BN + g] = sum_exp_score[qi];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float fac_all[NQ], sum_all[NQ];
        _Pragma("clang loop unroll(full)")
        for (int qi = 0; qi < NQ; ++qi) {
          const float ms = stats[qi * BN + int(simd_lid)];
          const float fac = metal::fast::exp(ms - simd_max(ms));
          fac_all[qi] = fac;
          sum_all[qi] = simd_sum(stats[(NQ + qi) * BN + int(simd_lid)] * fac);
        }
        // Write (component, key) and read (key, component). In physical
        // coordinates this swaps the 4-bit group with bits 1...4 of the
        // lane while preserving bit zero. The permutation is its own
        // inverse, so the next chunk may overwrite this thread's last read.
        const uint xw = uint(col_lane) * 32u + uint(col_lane ^ g);
        const uint xr = simd_gid * 32u + (simd_gid ^ simd_lid);
        #pragma clang loop unroll(full)
        for (int qi = 0; qi < NQ; ++qi) {
          const float total_sum = sum_all[qi];
          // Get this key's normalization factor, then perform the first
          // step of the value butterfly while both keys are in registers.
          // Adjacent lanes keep alternating components of the combined row.
          const float fac = simd_shuffle(fac_all[qi], ushort(g));
          float acc = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int c0 = 0; c0 < 16; c0 += 2 * RB) {
            const bool rev = ((c0 / (2 * RB)) & 1) != 0;
            const uint dst = rev ? xr : xw, src = rev ? xw : xr;
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < RB; ++r) {
        #pragma clang fp contract(off)
              const float even = fac * o[qi][c0 + 2*r], odd = fac * o[qi][c0 + 2*r+1];
              outputs[dst][r] = (half_key ? odd : even)
                + simd_shuffle_xor(half_key ? even : odd, ushort(1));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float vals[RB];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < RB; ++r) vals[r] = outputs[src][r];
            // Read back one combined value per pair. Lane bit zero is
            // now the component parity, so the remaining exchanges use 2..16.
            const bool upper2 = (simd_lid & 2u) != 0u;
            float r2[2];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 2; ++r) {
              const float even = vals[2*r], odd = vals[2*r+1];
              r2[r] = (upper2 ? odd : even)
                + simd_shuffle_xor(upper2 ? even : odd, ushort(2));
            }
            const bool upper4 = (simd_lid & 4u) != 0u;
            float r1[1];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 1; ++r) {
              const float even = r2[2*r], odd = r2[2*r+1];
              r1[r] = (upper4 ? odd : even)
                + simd_shuffle_xor(upper4 ? even : odd, ushort(4));
            }
            float val = r1[0];
            _Pragma("clang loop unroll(full)")
            for (int bit = 8; bit < 32; bit *= 2) val += simd_shuffle_xor(val, ushort(bit));
            if (jl / (2 * RB) == c0 / (2 * RB)) acc = val;
          }
          const float val = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
          if (simd_lid < 16u) {
            const int qh = q_head_base + qi;
            const size_t o_base = (size_t(tok) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
            PagedDirectSigmoid sig;
            out[o_base + size_t(jl)] = static_cast<T>(val) * sig(g_pre[qi]);
          }
        }
        """

    private static func wideTwinLaunch(width: Int) -> MLXFast.MLXFastKernel.Launch {
        wideTwinKernel.prepare(
            template: [("T", DType.bfloat16), ("W", width), ("KVH", 2), ("HQ", 16), ("GQA", 8)],
            grid: (512 * 8, width, 1), threadGroup: (512, 1, 1),
            outputShapes: [[1, width, 16 * headDim], [1], [1]],
            outputDTypes: [.bfloat16, .int32, .int32])
    }

    private static func wideStockLaunch(dtype: DType, width: Int) -> MLXFast.MLXFastKernel.Launch? {
        guard let kernel = wideKernels[width] else { return nil }
        return cachedLaunch(
            for: LaunchKey(
                dtype: dtype, kvH: 2, qH: 16, qL: width, verifyPlan: true, fast: true,
                rotaryDim: 0, variant: 2)
        ) {
            kernel.prepare(
                template: [("T", dtype), ("KVH", 2), ("HQ", 16), ("GQA", 8), ("HPT", 2)],
                grid: (1024 * 8, width / 2, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[1, width, 16 * headDim], [1], [1], [1], [width * 16 * (headDim / 8)]],
                outputDTypes: [dtype, .int32, .int32, .int32, .float32])
        }
    }

    private static func wideRegLaunch(dtype: DType, width: Int, hpt: Int, qMode: Int, reduce: Int = 2, foldMode: Int = 0) -> MLXFast.MLXFastKernel.Launch {
        cachedLaunch(
            for: LaunchKey(
                dtype: dtype, kvH: 2, qH: 16, qL: width, verifyPlan: true, fast: true,
                rotaryDim: 0, variant: 10 + hpt * 4 + qMode + 64 * reduce + 512 * foldMode)
        ) {
            wideRegKernel.prepare(
                template: [
                    ("T", dtype), ("W", width), ("KVH", 2), ("HQ", 16), ("GQA", 8),
                    ("HPT", hpt), ("QMODE", qMode), ("REDUCE_BLOCK", reduce), ("FOLD_MODE", foldMode),
                ],
                grid: (1024 * (16 / hpt), width, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[1, width, 16 * headDim], [1], [1]],
                outputDTypes: [dtype, .int32, .int32])
        }
    }

    private static func wideLaunch(dtype: DType, width: Int, scale: Float) -> WidePlan? {
        // Twin and fragment plans pack scaled BF16 queries. Its power-of-two
        // scale shifts the exponent without rounding normal activations.
        if let picked = cacheLock.withLock({ wideSelected[WideKey(dtype: dtype, width: width)] }),
            !picked.scaledQuery || scale == 1.0 / 16.0
        {
            return picked.launch
        }
        return wideStockLaunch(dtype: dtype, width: width).map { WidePlan($0) }
    }

    private static let pair8QKKernel = makePair8QK("cbv2_paged_verify_sdpa_pair8_qk_tg", pair8QKKernelSource)
    private static func makePair8QK(_ name: String, _ source: String) -> MLXFast.MLXFastKernel {
        pageKernel(
            name: name,
            inputNames: [
                "xq", "xk", "v", "gate", "segment",
                "table", "offsets", "meta", "vbase",
                "previous", "scale", "wq", "wk", "eps", "log_base",
            ],
            outputNames: ["out", "fence", "next_offsets_a", "next_offsets_b", "out_sums"],
            source: source,
            header: fastHeader)
    }
    private static let pair8RegQ: [Int: (name: String, kernel: MLXFast.MLXFastKernel)] = {
        var made = [Int: (name: String, kernel: MLXFast.MLXFastKernel)]()
        for (form, type) in [(1, "float"), (2, "T")] {
            guard let source = pair8QKRegSource(type) else { continue }
            let name = form == 1 ? "f32" : "bf"
            made[form] = (name, makePair8QK("cbv2_paged_verify_sdpa_pair8_qk_reg_\(name)", source))
        }
        if ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PAIR8_FOLD"] != "0",
            let bf = pair8QKRegSource("T")
        {
            // The ordinary pair8 check compares every output, both offsets
            // and the entire updated cache before the launch is timed.
            for mode in 1 ... 2 {
                let name = "bf_fold\(mode)"
                let source = "#define CBV2_PAIR8_FOLD \(mode)\n" + bf
                made[2 + mode] = (name, makePair8QK("cbv2_paged_verify_sdpa_pair8_qk_reg_\(name)", source))
            }
        }
        return made
    }()

    private static let pair8PrefetchEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_PAIR8_PREFETCH"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()
    nonisolated(unsafe) private static var pair8PrefetchVerified = [DType: Bool]()

    private static let pair8PrefetchPrologue = """
        if (threadgroup_position_in_grid.y >= 4u) {
          const uint pftg = threadgroup_position_in_grid.x;
          const uint tid = thread_index_in_threadgroup;
          const device uint4* pf = (const device uint4*)pf_w;
          uint acc = 0u;
          for (uint i = pftg * 1024u + tid; i < 524288u; i += 8192u) {
            const uint4 v = pf[i];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
          }
          if (acc == 0x9E3779B9u && tid == 0x7F4A7C15u) { pf_sink[0] = acc; }
          return;
        }
        """

    private static func makePair8QKPrefetch(_ name: String, _ source: String) -> MLXFast.MLXFastKernel {
        pageKernel(
            name: name,
            inputNames: [
                "xq", "xk", "v", "gate", "segment",
                "table", "offsets", "meta", "vbase",
                "previous", "scale", "wq", "wk", "eps", "log_base", "pf_w",
            ],
            outputNames: ["out", "fence", "next_offsets_a", "next_offsets_b", "out_sums", "pf_sink"],
            source: pair8PrefetchPrologue + source,
            header: fastHeader)
    }

    private static let pair8QKKernelPrefetch = makePair8QKPrefetch(
        "cbv2_paged_verify_sdpa_pair8_qk_tg_pf", pair8QKKernelSource)

    private static let pair8RegQPrefetch: [Int: MLXFast.MLXFastKernel] = {
        var made = [Int: MLXFast.MLXFastKernel]()
        for (form, type) in [(1, "float"), (2, "T")] {
            guard let source = pair8QKRegSource(type) else { continue }
            let name = form == 1 ? "f32" : "bf"
            made[form] = makePair8QKPrefetch("cbv2_paged_verify_sdpa_pair8_qk_reg_\(name)_pf", source)
        }
        if ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_PAIR8_FOLD"] != "0",
            let bf = pair8QKRegSource("T")
        {
            for mode in 1 ... 2 {
                let source = "#define CBV2_PAIR8_FOLD \(mode)\n" + bf
                made[2 + mode] = makePair8QKPrefetch(
                    "cbv2_paged_verify_sdpa_pair8_qk_reg_bf_fold\(mode)_pf", source)
            }
        }
        return made
    }()

    private static func pair8QKPrefetchLaunch(dtype: DType, form: Int? = nil) -> MLXFast.MLXFastKernel.Launch {
        let form = form ?? cacheLock.withLock { pair8QKForm[dtype] ?? 0 }
        return cachedLaunch(
            for: LaunchKey(
                dtype: dtype, kvH: 2, qH: 16, qL: 8, verifyPlan: true, fast: true, rotaryDim: 64,
                variant: 100 + form)
        ) {
            (pair8RegQPrefetch[form] ?? pair8QKKernelPrefetch).prepare(
                template: [
                    ("T", dtype), ("KVH", 2), ("HQ", 16), ("GQA", 8), ("HPT", 2), ("ROT", 64),
                ],
                grid: (1024 * 8, 5, 1),
                threadGroup: (1024, 1, 1),
                outputShapes: [
                    [1, 8, 16 * headDim], [1], [1], [1], [8 * 16 * (headDim / 8)], [1],
                ],
                outputDTypes: [dtype, .int32, .int32, .int32, .float32, .uint32])
        }
    }

    private static let pair8KernelSource = """
        constexpr int BN = 32, BD = 32, BDP = BD + 1, D = 256, S = 16, NQ = 2 * HPT, RB = 3;
        threadgroup float outputs[RB][BN * BDP];
        threadgroup float max_scores[NQ][BN];
        threadgroup float sum_exp_scores[NQ][BN];
        const int hg_idx = int(threadgroup_position_in_grid.x);
        const int q_pair_idx = int(threadgroup_position_in_grid.y);
        const uint lin = thread_index_in_threadgroup;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;
        const int pk = int(simd_gid) + 32 * int(simd_lid);
        const int page_raw = (pk < table_shape[0] * 16) ? table[pk >> 4] : 0;
        const int frontier = meta[1], bound0 = meta[3];
        const size_t v_offset = size_t(vbase[0]);
        if (hg_idx == 0 && q_pair_idx == 0) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          for (int vidx = int(lin); vidx < KVH * 8 * 32; vidx += 1024) {
            const int vec_d = vidx & 31, row_t = vidx >> 5, wh = row_t >> 3, wt = row_t & 7;
            const int pos = frontier + wt, wpage = table[pos >> 4] - bound0, wslot = pos & 15;
            const size_t dst = (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D + size_t(vec_d) * 8;
            paged_direct_copy8_to_seg<T>(segment + dst, k,
                int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3, k_s3);
            paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v,
                int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3, v_s3);
          }
          if (lin == 0u) {
            fence[0] = previous[0] + 1;
            const int off0 = offsets[0];
            next_offsets_a[0] = off0 + 4;
            next_offsets_b[0] = off0 + 8;
          }
        }
        const int q_head_base = hg_idx * HPT, kv_head_idx = q_head_base / GQA;
        const int my_page = page_raw - bound0, d0 = int(simd_lid) * 8;
        const float q_scale = scale[0];
        float qv[NQ][8], o[NQ][8], max_score[NQ], sum_exp_score[NQ];
        {
          const int64_t q_s1 = q_strides[1], q_s2 = q_strides[2], q_s3 = q_strides[3];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
            const int64_t qb = int64_t(qh) * q_s1 + int64_t(tok) * q_s2 + int64_t(d0) * q_s3;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) {
              qv[qi][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);
              o[qi][j] = 0.0f;
            }
            max_score[qi] = -metal::numeric_limits<float>::max();
            sum_exp_score[qi] = 0.0f;
          }
        }
        const device T* kbase = segment + size_t(kv_head_idx * S * D + d0);
        const device T* vbase_p = kbase + v_offset;
        float buf[8];
        int i = int(simd_gid), it = 0;
        for (; i < frontier; i += BN, ++it) {
          const int lp = simd_shuffle(my_page, ushort(it));
          const size_t src = size_t(uint(lp) * uint(KVH * S * D)) + size_t(uint(i & 15) * uint(D));
          const uint4 kp = *((const device uint4*)(kbase + src));
          const uint4 vp = *((const device uint4*)(vbase_p + src));
          paged_direct_unpack8<T>(kp, buf);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            float s = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) s += qv[qi][j] * buf[j];
            sc[qi] = simd_sum(s);
          }
          paged_direct_unpack8<T>(vp, buf);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
        }
        const int limit_a = frontier + q_pair_idx + 1, limit_b = frontier + q_pair_idx + 5;
        if (i < limit_b) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          const int lt = i - frontier;
          const int64_t kb = int64_t(kv_head_idx) * k_s1 + int64_t(lt) * k_s2 + int64_t(d0) * k_s3;
          const int64_t vb = int64_t(kv_head_idx) * v_s1 + int64_t(lt) * v_s2 + int64_t(d0) * v_s3;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= HPT || i < limit_a) {
              float s = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) s += qv[qi][j] * buf[j];
              sc[qi] = simd_sum(s);
            } else { sc[qi] = 0.0f; }
          }
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            if (qi >= HPT || i < limit_a)
              paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
        }
        const int out_d0 = int(simd_gid) * 8, jl = int(simd_lid & 7u);
        if (simd_lid == 0u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            max_scores[qi][simd_gid] = max_score[qi];
            sum_exp_scores[qi][simd_gid] = sum_exp_score[qi];
          }
        }
        const int64_t g_s1 = gate_strides[1], g_s2 = gate_strides[2], g_s3 = gate_strides[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int qi = 0; qi < NQ; ++qi) {
          const float ms = max_scores[qi][simd_lid];
          const float fac = metal::fast::exp(ms - simd_max(ms));
          const float total_sum = simd_sum(sum_exp_scores[qi][simd_lid] * fac);
          float acc = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int c0 = 0; c0 < 8; c0 += RB) {
            if (qi > 0 || c0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < RB; ++b)
              if (c0 + b < 8) outputs[b][simd_lid * BDP + simd_gid] = o[qi][c0 + b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < RB; ++b)
              if (c0 + b < 8) {
                const float total = simd_sum(outputs[b][simd_gid * BDP + simd_lid] * fac);
                acc = jl == (c0 + b) ? total : acc;
              }
          }
          const float val = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
          const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
          float my_y = 0.0f;
          if (simd_lid < 8u) {
            const size_t o_base = (size_t(tok) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
            const int64_t gb = int64_t(tok) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0 + jl) * g_s3;
            PagedDirectSigmoid sig;
            const T y_val = static_cast<T>(val) * sig(gate[gb]);
            out[o_base + size_t(jl)] = y_val;
            my_y = static_cast<float>(y_val);
          }
          const float y1 = simd_shuffle(my_y, ushort(1));
          const float y2 = simd_shuffle(my_y, ushort(2));
          const float y3 = simd_shuffle(my_y, ushort(3));
          const float y4 = simd_shuffle(my_y, ushort(4));
          const float y5 = simd_shuffle(my_y, ushort(5));
          const float y6 = simd_shuffle(my_y, ushort(6));
          const float y7 = simd_shuffle(my_y, ushort(7));
          if (simd_lid == 0u) {
            float lane_sum = 0.0f;
            lane_sum += my_y; lane_sum += y1; lane_sum += y2; lane_sum += y3;
            lane_sum += y4; lane_sum += y5; lane_sum += y6; lane_sum += y7;
            out_sums[(size_t(tok) * size_t(HQ) + size_t(qh)) * (D / 8) + size_t(simd_gid)] = lane_sum;
          }
        }
        """

    /// Software-pipelined depth-1 KV prefetch (+8 regs, 0 spill) + 128-bit unit-stride
    /// `q` loads + hoisted `g_pre[4]` gate loads + XOR-swizzled 4-bank `16.00 KiB` TGP
    /// (`outputs[4][32 * 32]`, aliasing `max_scores`/`sum_exp_scores` in `outputs[0]`
    /// to cut `24 -> 17` 1024-thread barriers with 0 bank conflicts and 0 ULP diff).
    /// Kill: `DARKBLOOM_QWEN4_QSA_PAIR8_PIPE=0`.
    private static let pair8PipeKernelSource = """
        constexpr int BN = 32, BD = 32, D = 256, S = 16, NQ = 2 * HPT;
        threadgroup float outputs[4][BN * BD];
        const int hg_idx = int(threadgroup_position_in_grid.x);
        const int q_pair_idx = int(threadgroup_position_in_grid.y);
        const uint lin = thread_index_in_threadgroup;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint simd_lid = thread_index_in_simdgroup;
        const int pk = int(simd_gid) + 32 * int(simd_lid);
        const int page_raw = (pk < table_shape[0] * 16) ? table[pk >> 4] : 0;
        const int frontier = meta[1], bound0 = meta[3];
        const size_t v_offset = size_t(vbase[0]);
        if (hg_idx == 0 && q_pair_idx == 0) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          for (int vidx = int(lin); vidx < KVH * 8 * 32; vidx += 1024) {
            const int vec_d = vidx & 31, row_t = vidx >> 5, wh = row_t >> 3, wt = row_t & 7;
            const int pos = frontier + wt, wpage = table[pos >> 4] - bound0, wslot = pos & 15;
            const size_t dst = (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D + size_t(vec_d) * 8;
            paged_direct_copy8_to_seg<T>(segment + dst, k,
                int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3, k_s3);
            paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v,
                int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3, v_s3);
          }
          if (lin == 0u) {
            fence[0] = previous[0] + 1;
            const int off0 = offsets[0];
            next_offsets_a[0] = off0 + 4;
            next_offsets_b[0] = off0 + 8;
          }
        }
        const int q_head_base = hg_idx * HPT, kv_head_idx = q_head_base / GQA;
        const int my_page = page_raw - bound0, d0 = int(simd_lid) * 8;
        const float q_scale = scale[0];
        static_assert(NQ * D == BN * BD, "q_tg");
        threadgroup float* q_tg = &outputs[0][0];
        float o[NQ][8], max_score[NQ], sum_exp_score[NQ];
        {
          const int64_t q_s1 = q_strides[1], q_s2 = q_strides[2], q_s3 = q_strides[3];
          const bool q_vec = (q_s3 == 1);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            if (simd_gid == 0u) {
              const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
              const int64_t qb = int64_t(qh) * q_s1 + int64_t(tok) * q_s2 + int64_t(d0) * q_s3;
              float tmp[8];
              if (q_vec && (reinterpret_cast<ulong>(q + qb) & 15ul) == 0ul)
                paged_direct_unpack8<T>(*((const device uint4*)(q + qb)), tmp);
              else _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j)
                tmp[j] = static_cast<float>(q[qb + int64_t(j) * q_s3]);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) q_tg[qi * D + j * 32 + int(simd_lid)] = q_scale * tmp[j];
            }
            _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; ++j) o[qi][j] = 0.0f;
            max_score[qi] = -metal::numeric_limits<float>::max();
            sum_exp_score[qi] = 0.0f;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device T* kbase = segment + size_t(kv_head_idx * S * D + d0);
        const device T* vbase_p = kbase + v_offset;
        float buf[8];
        int i = int(simd_gid), it = 0;
        uint4 kp_cur = uint4(0), vp_cur = uint4(0);
        if (i < frontier) {
          const int lp0 = simd_shuffle(my_page, ushort(0));
          const size_t src0 = size_t(uint(lp0) * uint(KVH * S * D)) + size_t(uint(i & 15) * uint(D));
          kp_cur = *((const device uint4*)(kbase + src0));
          vp_cur = *((const device uint4*)(vbase_p + src0));
        }
        for (; i < frontier; i += BN, ++it) {
          const int i_next = i + BN;
          const bool has_next = i_next < frontier;
          uint4 kp_next = uint4(0), vp_next = uint4(0);
          if (has_next) {
            const int lp_next = simd_shuffle(my_page, ushort(it + 1));
            const size_t src_next =
                size_t(uint(lp_next) * uint(KVH * S * D)) + size_t(uint(i_next & 15) * uint(D));
            kp_next = *((const device uint4*)(kbase + src_next));
            vp_next = *((const device uint4*)(vbase_p + src_next));
          }
          paged_direct_unpack8<T>(kp_cur, buf);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            float s = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 8; ++j) s += q_tg[qi * D + j * 32 + int(simd_lid)] * buf[j];
            sc[qi] = simd_sum(s);
          }
          paged_direct_unpack8<T>(vp_cur, buf);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
          kp_cur = kp_next;
          vp_cur = vp_next;
        }
        const int limit_a = frontier + q_pair_idx + 1, limit_b = frontier + q_pair_idx + 5;
        if (i < limit_b) {
          const int64_t k_s1 = k_strides[1], k_s2 = k_strides[2], k_s3 = k_strides[3];
          const int64_t v_s1 = v_strides[1], v_s2 = v_strides[2], v_s3 = v_strides[3];
          const int lt = i - frontier;
          const int64_t kb = int64_t(kv_head_idx) * k_s1 + int64_t(lt) * k_s2 + int64_t(d0) * k_s3;
          const int64_t vb = int64_t(kv_head_idx) * v_s1 + int64_t(lt) * v_s2 + int64_t(d0) * v_s3;
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
          float sc[NQ];
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= HPT || i < limit_a) {
              float s = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) s += q_tg[qi * D + j * 32 + int(simd_lid)] * buf[j];
              sc[qi] = simd_sum(s);
            } else { sc[qi] = 0.0f; }
          }
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < 8; ++j) buf[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi)
            if (qi >= HPT || i < limit_a)
              paged_direct_online_step(sc[qi], buf, max_score[qi], sum_exp_score[qi], o[qi]);
        }
        const int out_d0 = int(simd_gid) * 8, jl = int(simd_lid & 7u);
        const int64_t g_s1 = gate_strides[1], g_s2 = gate_strides[2], g_s3 = gate_strides[3];
        T g_pre[NQ];
        if (simd_lid < 8u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
            g_pre[qi] = gate[int64_t(tok) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0 + jl) * g_s3];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lid == 0u) {
          _Pragma("clang loop unroll(full)")
          for (int qi = 0; qi < NQ; ++qi) {
            outputs[0][qi * BN + int(simd_gid)] = max_score[qi];
            outputs[0][(NQ + qi) * BN + int(simd_gid)] = sum_exp_score[qi];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float fac_all[NQ], sum_all[NQ];
        _Pragma("clang loop unroll(full)")
        for (int qi = 0; qi < NQ; ++qi) {
          const float ms = outputs[0][qi * BN + int(simd_lid)];
          const float fac = metal::fast::exp(ms - simd_max(ms));
          fac_all[qi] = fac;
          sum_all[qi] = simd_sum(outputs[0][(NQ + qi) * BN + int(simd_lid)] * fac);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint xw = simd_lid * uint(BD) + (simd_gid ^ simd_lid);
        const uint xr = simd_gid * uint(BD) + (simd_gid ^ simd_lid);
        #pragma clang loop unroll(full)
        for (int qi = 0; qi < NQ; ++qi) {
          const float fac = fac_all[qi];
          const float total_sum = sum_all[qi];
          float acc = 0.0f;
          _Pragma("clang loop unroll(full)")
          for (int c0 = 0; c0 < 8; c0 += 4) {
            if (qi > 0 || c0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < 4; ++b) outputs[b][xw] = o[qi][c0 + b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (int b = 0; b < 4; ++b) {
              const float total = simd_sum(outputs[b][xr] * fac);
              acc = jl == (c0 + b) ? total : acc;
            }
          }
          const float val = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
          const int tok = q_pair_idx + (qi / HPT) * 4, qh = q_head_base + (qi % HPT);
          float my_y = 0.0f;
          if (simd_lid < 8u) {
            const size_t o_base = (size_t(tok) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
            PagedDirectSigmoid sig;
            const T y_val = static_cast<T>(val) * sig(g_pre[qi]);
            out[o_base + size_t(jl)] = y_val;
            my_y = static_cast<float>(y_val);
          }
          const float y1 = simd_shuffle(my_y, ushort(1));
          const float y2 = simd_shuffle(my_y, ushort(2));
          const float y3 = simd_shuffle(my_y, ushort(3));
          const float y4 = simd_shuffle(my_y, ushort(4));
          const float y5 = simd_shuffle(my_y, ushort(5));
          const float y6 = simd_shuffle(my_y, ushort(6));
          const float y7 = simd_shuffle(my_y, ushort(7));
          if (simd_lid == 0u) {
            float lane_sum = 0.0f;
            lane_sum += my_y; lane_sum += y1; lane_sum += y2; lane_sum += y3;
            lane_sum += y4; lane_sum += y5; lane_sum += y6; lane_sum += y7;
            out_sums[(size_t(tok) * size_t(HQ) + size_t(qh)) * (D / 8) + size_t(simd_gid)] = lane_sum;
          }
        }
        """

    private static let fastKernelSource = """
            constexpr int BN = 32;
            constexpr int BD = 32;
            constexpr int D = 256;
            constexpr int S = 16;

            constexpr int BDP = BD + 1;
            constexpr int RB = 6;
            threadgroup float outputs[RB][BN * BDP];
            threadgroup float max_scores[HPT][BN];
            threadgroup float sum_exp_scores[HPT][BN];
            #ifdef CBV2_QK_PREWORK
            threadgroup T qrow[HPT][D];
            threadgroup T krow[4][D];
            #endif

            const int hg_idx = int(threadgroup_position_in_grid.x);
            const int q_seq_idx = int(threadgroup_position_in_grid.y);
            const uint lin = thread_index_in_threadgroup;
            const uint simd_gid = simdgroup_index_in_threadgroup;
            const uint simd_lid = thread_index_in_simdgroup;

            // Lane l holds the page of this simdgroup's key iteration l (bounded by the
            // table's own length, so this read does not wait for meta).
            const int pk = int(simdgroup_index_in_threadgroup) + 32 * int(thread_index_in_simdgroup);
            const int page_raw = (pk < table_shape[0] * 16) ? table[pk >> 4] : 0;
            const int N = meta[0];
            const int frontier = meta[1];
            const int qL = meta[2];
            const int bound0 = meta[3];
            const size_t v_offset = size_t(vbase[0]);

            // Fused single-writer in-place KV write, as in the verify launch.
            #ifndef CBV2_QK_PREWORK
            if (hg_idx == 0 && q_seq_idx == 0) {
              const int total_vecs = KVH * qL * 32;
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (int vidx = int(lin); vidx < total_vecs; vidx += 1024) {
                const int vec_d = vidx & 31;
                const int row_t = vidx >> 5;
                const int wh = row_t / qL;
                const int wt = row_t % qL;
                const int pos = frontier + wt;
                const int wpage = table[pos >> 4] - bound0;
                const int wslot = pos & 15;
                const size_t dst =
                    (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D
                    + size_t(vec_d) * 8;
                const int64_t k_base =
                    int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3;
                const int64_t v_base =
                    int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3;
                paged_direct_copy8_to_seg<T>(segment + dst, k, k_base, k_s3);
                paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v, v_base, v_s3);
              }
              if (lin == 0) {
                fence[0] = previous[0] + 1;
                next_offsets[0] = offsets[0] + qL;
              }
            }
            #endif

            const int q_head_base = hg_idx * HPT;
            const int limit = DO_CAUSAL ? (N - qL + q_seq_idx + 1) : N;
            const int hist_limit = min(frontier, limit);
            const int my_page = page_raw - bound0;
            const int jl = int(simd_lid & 7u);
            T g_pre[HPT];
            {
              const int64_t g_s1 = gate_strides[1];
              const int64_t g_s2 = gate_strides[2];
              const int64_t g_s3 = gate_strides[3];
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < HPT; ++h) {
                const int64_t gb = int64_t(q_seq_idx) * g_s1 + int64_t(q_head_base + h) * g_s2
                    + int64_t(int(simd_gid) * 8 + jl) * g_s3;
                g_pre[h] = gate[gb];
              }
            }
            const int kv_head_idx = q_head_base / GQA;
            const int d0 = int(simd_lid) * 8;
            const float q_scale = scale[0];

            #ifdef CBV2_QK_PREWORK
            // q/k norm and rope of this threadgroup's rows (q_norm / k_norm, then the
            // rope of the first ROT values), each row with `qwen4_qsa_qk_norm_rope`'s
            // per-row code: simdgroup s < HPT takes the query row of head q_head_base + s,
            // HPT <= s < HPT + qL the key row of token s - HPT of this kv head.
            {
              constexpr int N_READS = 4;
              constexpr int BLOCKS = D / (32 * N_READS);
              constexpr int HALF = ROT / 2;
              static_assert(HALF == 8 * N_READS, "a rope partner sits 8 lanes up");
              const int sgp = int(simd_gid);
              const bool is_q = sgp < HPT;
              if (is_q || sgp < HPT + qL) {
                const uint lane = simd_lid;
                const int l = is_q ? q_seq_idx : sgp - HPT;
                const int64_t base = is_q
                    ? int64_t(l) * xq_strides[1] + int64_t(q_head_base + sgp) * xq_strides[2]
                    : int64_t(l) * xk_strides[1] + int64_t(kv_head_idx) * xk_strides[2];
                const int64_t step = is_q ? xq_strides[3] : xk_strides[3];
                const int offset = int(offsets[0]);
                const float pos_l = static_cast<float>(int(l) + offset);
                float costheta[N_READS];
                float sintheta[N_READS];
                for (int i2 = 0; i2 < N_READS; ++i2) {
                  const int d = int(lane) * N_READS + i2;
                  float dd = static_cast<float>(d) / static_cast<float>(HALF);
                  float inv_freq = metal::precise::exp2(-dd * log_base[0]);
                  float L_ = 1.0f * pos_l;
                  float theta = L_ * inv_freq;
                  costheta[i2] = metal::fast::cos(theta);
                  sintheta[i2] = metal::fast::sin(theta);
                }
                float values[BLOCKS * N_READS];
                float wvs[BLOCKS * N_READS];
                for (int blk = 0; blk < BLOCKS; ++blk) {
                  for (int i2 = 0; i2 < N_READS; ++i2) {
                    const int idx = blk * 32 * N_READS + int(lane) * N_READS + i2;
                    wvs[blk * N_READS + i2] =
                        static_cast<float>(is_q ? wq[idx * wq_strides[0]] : wk[idx * wk_strides[0]]);
                  }
                }
                float total = 0.0f;
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  for (int blk = 0; blk < BLOCKS; ++blk) {
                    for (int i2 = 0; i2 < N_READS; ++i2) {
                      const int idx = blk * 32 * N_READS + int(lane) * N_READS + i2;
                      const float v0 = static_cast<float>(is_q ? xq[base + idx * step] : xk[base + idx * step]);
                      values[blk * N_READS + i2] = v0;
                      const float squared = v0 * v0;
                      total = squared + total;
                    }
                  }
                  total = 0.0f + total;
                }
                total = simd_sum(total);
                T nrm[BLOCKS * N_READS];
                {
                  #pragma clang fp reassociate(off)
                  #pragma clang fp contract(off)
                  const float mean = total * (1.0f / float(D));
                  const float shifted = mean + eps[0];
                  const float inv = metal::precise::rsqrt(shifted);
                  for (int e = 0; e < BLOCKS * N_READS; ++e) {
                    const float n = values[e] * inv;
                    const float wscale = 1.0f + wvs[e];
                    nrm[e] = static_cast<T>(n * wscale);
                  }
                }
                threadgroup T* row = is_q ? qrow[sgp] : krow[sgp - HPT];
                T partner[N_READS];
                for (int i2 = 0; i2 < N_READS; ++i2) {
                  partner[i2] = simd_shuffle_down(nrm[i2], ushort(HALF / N_READS));
                }
                for (int blk = 0; blk < BLOCKS; ++blk) {
                  for (int i2 = 0; i2 < N_READS; ++i2) {
                    const int d = blk * 32 * N_READS + int(lane) * N_READS + i2;
                    if (d >= ROT) {
                      row[d] = nrm[blk * N_READS + i2];
                    } else if (d < HALF) {
                      float x1 = static_cast<float>(nrm[i2]);
                      float x2 = static_cast<float>(partner[i2]);
                      float rx1 = x1 * costheta[i2] - x2 * sintheta[i2];
                      float rx2 = x1 * sintheta[i2] + x2 * costheta[i2];
                      row[d] = static_cast<T>(rx1);
                      row[d + HALF] = static_cast<T>(rx2);
                    }
                  }
                }
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // The KV write of this kv head's window tokens: one threadgroup per kv head.
            if (q_seq_idx == 0 && q_head_base % GQA == 0) {
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (int vidx = int(lin); vidx < qL * 32; vidx += 1024) {
                const int vec_d = vidx & 31;
                const int wt = vidx >> 5;
                const int pos = frontier + wt;
                const int wpage = table[pos >> 4] - bound0;
                const int wslot = pos & 15;
                const size_t dst =
                    (((size_t)wpage * KVH + size_t(kv_head_idx)) * S + size_t(wslot)) * D
                    + size_t(vec_d) * 8;
                const int64_t v_base =
                    int64_t(kv_head_idx) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3;
                for (int e = 0; e < 8; ++e) {
                  segment[dst + size_t(e)] = krow[wt][vec_d * 8 + e];
                }
                paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v, v_base, v_s3);
              }
              if (hg_idx == 0 && lin == 0) {
                fence[0] = previous[0] + 1;
                next_offsets[0] = offsets[0] + qL;
              }
            }
            #endif
            float qv[HPT][8];
            float o[HPT][8];
            float max_score[HPT];
            float sum_exp_score[HPT];

            #ifndef CBV2_QK_PREWORK
            const int64_t q_s1 = q_strides[1];
            const int64_t q_s2 = q_strides[2];
            const int64_t q_s3 = q_strides[3];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              const int qh = q_head_base + h;
              const int64_t qb =
                  int64_t(qh) * q_s1 + int64_t(q_seq_idx) * q_s2 + int64_t(d0) * q_s3;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                qv[h][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);
                o[h][j] = 0.0f;
              }
              max_score[h] = -metal::numeric_limits<float>::max();
              sum_exp_score[h] = 0.0f;
            }
            #else
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                qv[h][j] = q_scale * static_cast<float>(qrow[h][d0 + j]);
                o[h][j] = 0.0f;
              }
              max_score[h] = -metal::numeric_limits<float>::max();
              sum_exp_score[h] = 0.0f;
            }
            #endif

            float kv[8];
            float vv[8];
            // This simdgroup's key among the newest tokens [frontier, limit), if any, read
            // before the history loop.
            const int i_new = frontier + ((int(simd_gid) - frontier) % BN + BN) % BN;
            float kn[8];
            float vn[8];
            if (i_new < limit) {
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              const int local_t = i_new - frontier;
              const int64_t vb =
                  int64_t(kv_head_idx) * v_s1 + int64_t(local_t) * v_s2 + int64_t(d0) * v_s3;
            #ifdef CBV2_QK_PREWORK
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                kn[j] = static_cast<float>(krow[local_t][d0 + j]);
                vn[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
              }
            #else
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t kb =
                  int64_t(kv_head_idx) * k_s1 + int64_t(local_t) * k_s2 + int64_t(d0) * k_s3;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                kn[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
                vn[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
              }
            #endif
            }
            // Page p, slot s of this kv head and lane: kbase + p * KVH * S * D + s * D.
            const device T* kbase = segment + size_t(kv_head_idx * S * D + d0);
            const device T* vbase_p = kbase + v_offset;

            // Pass 1: historical keys [0, hist_limit) from the paged segment, UNR keys'
            // loads issued before their scores and updates.
            int i = int(simd_gid);
            {
              int it = 0;
              for (; i + BN * (UNR - 1) < hist_limit; i += BN * UNR, it += UNR) {
                uint4 kp[UNR];
                uint4 vp[UNR];
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < UNR; ++u) {
                  const int ii = i + BN * u;
                  const int lp = simd_shuffle(my_page, ushort(it + u));
                  const size_t src = size_t(uint(lp) * uint(KVH * S * D)) + size_t(uint(ii & 15) * uint(D));
                  kp[u] = *((const device uint4*)(kbase + src));
                  vp[u] = *((const device uint4*)(vbase_p + src));
                }
                float sc[UNR][HPT];
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < UNR; ++u) {
                  paged_direct_unpack8<T>(kp[u], kv);
                  _Pragma("clang loop unroll(full)")
                  for (int h = 0; h < HPT; ++h) {
                    float score = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 8; ++j) {
                      score += qv[h][j] * kv[j];
                    }
                    sc[u][h] = simd_sum(score);
                  }
                }
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < UNR; ++u) {
                  paged_direct_unpack8<T>(vp[u], vv);
                  _Pragma("clang loop unroll(full)")
                  for (int h = 0; h < HPT; ++h) {
                    const float score = sc[u][h];
                    float new_max = max(max_score[h], score);
                    float factor = metal::fast::exp(max_score[h] - new_max);
                    float exp_score = metal::fast::exp(score - new_max);
                    max_score[h] = new_max;
                    sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < 8; ++j) {
                      o[h][j] = o[h][j] * factor + exp_score * vv[j];
                    }
                  }
                }
              }
              for (; i < hist_limit; i += BN, ++it) {
                const int lp = simd_shuffle(my_page, ushort(it));
                const size_t src = size_t(uint(lp) * uint(KVH * S * D)) + size_t(uint(i & 15) * uint(D));
                paged_direct_unpack8<T>(*((const device uint4*)(kbase + src)), kv);
                paged_direct_unpack8<T>(*((const device uint4*)(vbase_p + src)), vv);
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  float score = 0.0f;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    score += qv[h][j] * kv[j];
                  }
                  score = simd_sum(score);
                  float new_max = max(max_score[h], score);
                  float factor = metal::fast::exp(max_score[h] - new_max);
                  float exp_score = metal::fast::exp(score - new_max);
                  max_score[h] = new_max;
                  sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    o[h][j] = o[h][j] * factor + exp_score * vv[j];
                  }
                }
              }
            }

            // Pass 2: the newest key, if this simdgroup has one (i == i_new here).
            if (i < limit) {
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < HPT; ++h) {
                float score = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  score += qv[h][j] * kn[j];
                }
                score = simd_sum(score);
                float new_max = max(max_score[h], score);
                float factor = metal::fast::exp(max_score[h] - new_max);
                float exp_score = metal::fast::exp(score - new_max);
                max_score[h] = new_max;
                sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  o[h][j] = o[h][j] * factor + exp_score * vn[j];
                }
              }
            }

            // Cross-simdgroup reduction in the reference order. The 8 * HPT output values
            // of each simdgroup are transposed through a padded buffer RB at a time; each
            // dimension's sum over the 32 simdgroups is one simd_sum, and lane j keeps
            // dimension j.
            const int out_d0 = int(simd_gid) * 8;
            constexpr int NV = 8 * HPT;
            constexpr int ROUNDS = (NV + RB - 1) / RB;
            float x[HPT][8];
            float factor[HPT];
            float total_sum[HPT];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < ROUNDS; ++r) {
              if (r > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
              if (r == 0 && simd_lid == 0) {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  max_scores[h][simd_gid] = max_score[h];
                  sum_exp_scores[h][simd_gid] = sum_exp_score[h];
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int b = 0; b < RB; ++b) {
                const int f = r * RB + b;
                if (f < NV) {
                  outputs[b][simd_lid * BDP + simd_gid] = o[f / 8][f % 8];
                }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (r == 0) {
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  const float ms = max_scores[h][simd_lid];
                  const float new_max = simd_max(ms);
                  factor[h] = metal::fast::exp(ms - new_max);
                  total_sum[h] = simd_sum(sum_exp_scores[h][simd_lid] * factor[h]);
                }
              }
              _Pragma("clang loop unroll(full)")
              for (int b = 0; b < RB; ++b) {
                const int f = r * RB + b;
                if (f < NV) {
                  x[f / 8][f % 8] = outputs[b][simd_gid * BDP + simd_lid] * factor[f / 8];
                }
              }
            }
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              float acc = 0.0f;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                const float total = simd_sum(x[h][j]);
                acc = int(simd_lid & 7u) == j ? total : acc;
              }
              const float val = total_sum[h] == 0.0f ? acc : metal::precise::divide(acc, total_sum[h]);
              if (simd_lid < 8) {
                const int qh = q_head_base + h;
                const size_t o_base =
                    (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                PagedDirectSigmoid sig;
                const T attn_val = static_cast<T>(val);
                out[o_base + size_t(jl)] = attn_val * sig(g_pre[h]);
              }
            }
            """

    // Keep diagonal values in registers. Their slots hold the per-group softmax
    // statistics. Alternating the transpose direction lets each thread overwrite
    // only its own last read, with one publish barrier per four output channels.
    private static let fastKernelSource16K: String = {
        let oldDecl = """
            constexpr int BDP = BD + 1;
            constexpr int RB = 6;
            threadgroup float outputs[RB][BN * BDP];
            threadgroup float max_scores[HPT][BN];
            threadgroup float sum_exp_scores[HPT][BN];
            #ifdef CBV2_QK_PREWORK
            threadgroup T qrow[HPT][D];
            threadgroup T krow[4][D];
            #endif
            """
        let newDecl = """
            constexpr int RB = 4;
            threadgroup float outputs[RB][BN * BD];
            #ifdef CBV2_QK_PREWORK
            threadgroup T* qrow_flat = (threadgroup T*)(&outputs[0][0]);
            threadgroup T* krow_flat = qrow_flat + HPT * D;
            #define qrow_el(h, d) qrow_flat[(h) * D + (d)]
            #define krow_el(w, d) krow_flat[(w) * D + (d)]
            #endif
            """
        let marker = "// Cross-simdgroup reduction in the reference order."
        var s = fastKernelSource
            .replacingOccurrences(of: oldDecl, with: newDecl)
            .replacingOccurrences(
                of: "threadgroup T* row = is_q ? qrow[sgp] : krow[sgp - HPT];",
                with: "threadgroup T* row = is_q ? (qrow_flat + sgp * D) : (krow_flat + (sgp - HPT) * D);")
            .replacingOccurrences(of: "krow[wt][vec_d * 8 + e]", with: "krow_el(wt, vec_d * 8 + e)")
            .replacingOccurrences(of: "qrow[h][d0 + j]", with: "qrow_el(h, d0 + j)")
            .replacingOccurrences(of: "krow[local_t][d0 + j]", with: "krow_el(local_t, d0 + j)")
        guard let cut = s.range(of: marker) else { return fastKernelSource }
        return String(s[..<cut.lowerBound]) + """
            static_assert(HPT == 1 || HPT == 2, "four banks hold up to two pairs of softmax statistics");
            const int out_d0 = int(simd_gid) * 8;
            const uint col = (simd_gid + simd_lid) & 31u;
            const uint a = simd_lid * BD + col;
            const uint b = simd_gid * BD + col;
            const bool diagonal = simd_gid == simd_lid;
            float acc_h[HPT] = {};
            float factor[HPT], total_sum[HPT];
            #ifdef CBV2_QK_PREWORK
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #endif
            if (diagonal) {
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < HPT; ++h) {
                outputs[2 * h][a] = max_score[h];
                outputs[2 * h + 1][a] = sum_exp_score[h];
              }
            }
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 8 * HPT / RB; ++r) {
              const uint dst = (r & 1) ? b : a;
              const uint src = (r & 1) ? a : b;
              const int h = r * RB / 8, j = r * RB % 8;
              if (!diagonal) {
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < RB; ++i) outputs[i][dst] = o[h][j + i];
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (j == 0) {
                const uint diag = simd_lid * BD + ((2u * simd_lid) & 31u);
                const float ms = outputs[2 * h][diag];
                factor[h] = metal::fast::exp(ms - simd_max(ms));
                total_sum[h] = simd_sum(outputs[2 * h + 1][diag] * factor[h]);
              }
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < RB; ++i) {
                const float value = diagonal ? o[h][j + i] : outputs[i][src];
                const float total = simd_sum(value * factor[h]);
                if (jl == j + i) acc_h[h] = total;
              }
            }
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              const float val = total_sum[h] == 0.0f ? acc_h[h] : metal::precise::divide(acc_h[h], total_sum[h]);
              if (simd_lid < 8) {
                const int qh = q_head_base + h;
                const size_t o_base =
                    (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                PagedDirectSigmoid sig;
                const T attn_val = static_cast<T>(val);
                out[o_base + size_t(jl)] = attn_val * sig(g_pre[h]);
              }
            }
            #ifdef CBV2_QK_PREWORK
            #undef qrow_el
            #undef krow_el
            #endif
            """
    }()

    private static let kernelSource = """
            constexpr int BN = 32;
            constexpr int BD = 32;
            constexpr int D = 256;
            constexpr int S = 16;

            threadgroup float outputs[4][BN * BD];
            threadgroup float max_scores[BN];
            threadgroup float sum_exp_scores[BN];

            const int hg_idx = int(threadgroup_position_in_grid.x);
            const int q_seq_idx = int(threadgroup_position_in_grid.y);
            const uint lin = thread_index_in_threadgroup;
            const uint simd_gid = simdgroup_index_in_threadgroup;
            const uint simd_lid = thread_index_in_simdgroup;

            const int N = meta[0];
            const int frontier = meta[1];
            const int qL = meta[2];
            const int bound0 = meta[3];
            const size_t v_offset = size_t(vbase[0]);

            // Fused single-writer in-place KV write for the window's L tokens.
            // Every threadgroup reads tokens [frontier, N) directly from k/v,
            // never from the newly written segment slots, so this is race-free.
            if (hg_idx == 0 && q_seq_idx == 0) {
              const int total_vecs = KVH * qL * 32;
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (int vidx = int(lin); vidx < total_vecs; vidx += 1024) {
                const int vec_d = vidx & 31;
                const int row_t = vidx >> 5;
                const int wh = row_t / qL;
                const int wt = row_t % qL;
            #ifdef CBV2_PAGED_VERIFY_PLAN
                const int pos = frontier + wt;
                const int wpage = table[pos >> 4] - bound0;
                const int wslot = pos & 15;
            #else
                const int wpage = write_slots[wt * 2];
                const int wslot = write_slots[wt * 2 + 1];
            #endif
                const size_t dst =
                    (((size_t)wpage * KVH + size_t(wh)) * S + size_t(wslot)) * D
                    + size_t(vec_d) * 8;
                const int64_t k_base =
                    int64_t(wh) * k_s1 + int64_t(wt) * k_s2 + int64_t(vec_d * 8) * k_s3;
                const int64_t v_base =
                    int64_t(wh) * v_s1 + int64_t(wt) * v_s2 + int64_t(vec_d * 8) * v_s3;
                paged_direct_copy8_to_seg<T>(segment + dst, k, k_base, k_s3);
                paged_direct_copy8_to_seg<T>(segment + v_offset + dst, v, v_base, v_s3);
              }
              if (lin == 0) {
                fence[0] = previous[0] + 1;
            #ifdef CBV2_PAGED_VERIFY_PLAN
                next_offsets[0] = offsets[0] + qL;
            #endif
              }
            }

            const int q_head_base = hg_idx * HPT;
            const int kv_head_idx = q_head_base / GQA;
            const int d0 = int(simd_lid) * 8;
            const float q_scale = scale[0];

            float qv[HPT][8];
            float o[HPT][8];
            float max_score[HPT];
            float sum_exp_score[HPT];

            const int64_t q_s1 = q_strides[1];
            const int64_t q_s2 = q_strides[2];
            const int64_t q_s3 = q_strides[3];
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              const int qh = q_head_base + h;
              const int64_t qb =
                  int64_t(qh) * q_s1 + int64_t(q_seq_idx) * q_s2 + int64_t(d0) * q_s3;
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 8; ++j) {
                qv[h][j] = q_scale * static_cast<float>(q[qb + int64_t(j) * q_s3]);
                o[h][j] = 0.0f;
              }
              max_score[h] = -metal::numeric_limits<float>::max();
              sum_exp_score[h] = 0.0f;
            }

            const int limit = DO_CAUSAL ? (N - qL + q_seq_idx + 1) : N;
            const int hist_limit = min(frontier, limit);
            float kv[8];
            float vv[8];

            // Pass 1: historical keys [0, hist_limit) read directly from paged segment.
            int i = int(simd_gid);
            for (; i < hist_limit; i += BN) {
              const int page = table[i >> 4];
              const int local_page = page - bound0;
              const size_t src =
                  (((size_t)local_page * KVH + size_t(kv_head_idx)) * S + size_t(i & 15)) * D
                  + size_t(d0);
              paged_direct_load8_aligned<T>(segment + src, kv);
              paged_direct_load8_aligned<T>(segment + v_offset + src, vv);
              _Pragma("clang loop unroll(full)")
              for (int h = 0; h < HPT; ++h) {
                float score = 0.0f;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  score += qv[h][j] * kv[j];
                }
                score = simd_sum(score);
                float new_max = max(max_score[h], score);
                float factor = metal::fast::exp(max_score[h] - new_max);
                float exp_score = metal::fast::exp(score - new_max);
                max_score[h] = new_max;
                sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  o[h][j] = o[h][j] * factor + exp_score * vv[j];
                }
              }
            }

            // Pass 2: newest keys [frontier, limit) read directly from input k/v.
            if (i < limit) {
              const int64_t k_s1 = k_strides[1];
              const int64_t k_s2 = k_strides[2];
              const int64_t k_s3 = k_strides[3];
              const int64_t v_s1 = v_strides[1];
              const int64_t v_s2 = v_strides[2];
              const int64_t v_s3 = v_strides[3];
              for (; i < limit; i += BN) {
                const int local_t = i - frontier;
                const int64_t kb =
                    int64_t(kv_head_idx) * k_s1 + int64_t(local_t) * k_s2 + int64_t(d0) * k_s3;
                const int64_t vb =
                    int64_t(kv_head_idx) * v_s1 + int64_t(local_t) * v_s2 + int64_t(d0) * v_s3;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  kv[j] = static_cast<float>(k[kb + int64_t(j) * k_s3]);
                  vv[j] = static_cast<float>(v[vb + int64_t(j) * v_s3]);
                }
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < HPT; ++h) {
                  float score = 0.0f;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    score += qv[h][j] * kv[j];
                  }
                  score = simd_sum(score);
                  float new_max = max(max_score[h], score);
                  float factor = metal::fast::exp(max_score[h] - new_max);
                  float exp_score = metal::fast::exp(score - new_max);
                  max_score[h] = new_max;
                  sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
                  _Pragma("clang loop unroll(full)")
                  for (int j = 0; j < 8; ++j) {
                    o[h][j] = o[h][j] * factor + exp_score * vv[j];
                  }
                }
              }
            }

            // Cross-simdgroup reduction (exact sdpa_vector order, 4-bank buffer)
            // + fused sigmoid output gate into contiguous [1, qL, HQ * D] layout.
            const int64_t g_s1 = gate_strides[1];
            const int64_t g_s2 = gate_strides[2];
            const int64_t g_s3 = gate_strides[3];
            const int out_d0 = int(simd_gid) * 8;

            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < HPT; ++h) {
              if (h > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
              if (simd_lid == 0) {
                max_scores[simd_gid] = max_score[h];
                sum_exp_scores[simd_gid] = sum_exp_score[h];
              }
            #ifdef CBV2_PAGED_VERIFY_PLAN
              // These stores are independent of max_scores and sum_exp_scores.
              // Publish all three arrays across the same barrier.
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                outputs[j][simd_lid * BD + simd_gid] = o[h][j];
              }
            #endif
              threadgroup_barrier(mem_flags::mem_threadgroup);
              float ms = max_scores[simd_lid];
              float new_max = simd_max(ms);
              float factor = metal::fast::exp(ms - new_max);
              float total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

            #ifndef CBV2_PAGED_VERIFY_PLAN
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                outputs[j][simd_lid * BD + simd_gid] = o[h][j];
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            #endif
              float out_vals[8];
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                float acc = simd_sum(outputs[j][simd_gid * BD + simd_lid] * factor);
                out_vals[j] = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                outputs[j][simd_lid * BD + simd_gid] = o[h][4 + j];
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              _Pragma("clang loop unroll(full)")
              for (int j = 0; j < 4; ++j) {
                float acc = simd_sum(outputs[j][simd_gid * BD + simd_lid] * factor);
                out_vals[4 + j] = total_sum == 0.0f ? acc : metal::precise::divide(acc, total_sum);
              }

              if (simd_lid == 0) {
                const int qh = q_head_base + h;
                const size_t o_base =
                    (size_t(q_seq_idx) * size_t(HQ) + size_t(qh)) * D + size_t(out_d0);
                const int64_t gb =
                    int64_t(q_seq_idx) * g_s1 + int64_t(qh) * g_s2 + int64_t(out_d0) * g_s3;
                PagedDirectSigmoid sig;
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 8; ++j) {
                  const T attn_val = static_cast<T>(out_vals[j]);
                  const T g_val = gate[gb + int64_t(j) * g_s3];
                  out[o_base + size_t(j)] = attn_val * sig(g_val);
                }
              }
            }
            """

    /// One verify window of the self-check: `fastVerifyKernel` against
    /// `verifyKernel` on the same inputs (separate segment copies), bit for
    /// bit: output, fence, next offsets and the written segment.
    private static func checkFast(
        dtype: DType, width qL: Int, keys n: Int, seed: UInt64, magnitude: Float,
        use16K: Bool = false, useW3: Bool = false
    ) -> Bool {
        let kvH = 2
        let qH = 16
        let frontier = n - qL
        let rowPages = (n + pageSize - 1) / pageSize
        let segmentPages = rowPages + 3
        let bound0 = 5
        let pageElements = kvH * pageSize * headDim
        let valueOffset = segmentPages * pageElements
        // Local page 0 stays unused; the row's pages are a permutation of the rest.
        let order = MLXRandom.randInt(
            Int32(0) ..< Int32(1 << 30), [segmentPages - 1], key: MLXRandom.key(seed + 7)
        ).asArray(Int32.self)
        let localPages = (1 ..< segmentPages).sorted { order[$0 - 1] < order[$1 - 1] }
        let table = MLXArray(localPages.prefix(rowPages).map { Int32($0 + bound0) })
        func segment() -> MLXArray {
            MLXRandom.normal([2 * valueOffset], key: MLXRandom.key(seed + 1)).asType(dtype)
        }
        let segmentA = segment()
        let segmentB = segment()
        let queries =
            (MLXRandom.normal([1, qH, qL, headDim], key: MLXRandom.key(seed + 2)) * magnitude)
            .asType(dtype)
        let keys = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(seed + 3))
            .asType(dtype)
        let values = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(seed + 4))
            .asType(dtype)
        // The model's gate is a strided view; this one is too.
        let gate =
            (MLXRandom.normal([1, qL, qH, 2 * headDim], key: MLXRandom.key(seed + 5)) * 2)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let offsets = MLXArray([Int32(frontier)])
        let meta = MLXArray([Int32(n), Int32(frontier), Int32(qL), Int32(bound0)])
        let vbase = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
        let previous = MLXArray([Int32(3)])
        let scale = MLXArray([Float(1.0 / 16.0)])
        eval(segmentA, segmentB, table, queries, keys, values, gate)
        func run(_ fast: Bool, _ storage: MLXArray) -> [MLXArray] {
            launch(
                dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: fast,
                use16K: fast ? use16K : false, useW3: fast && useW3)([
                queries, keys, values, gate, storage, table, offsets, meta, vbase,
                previous, scale,
            ])
        }
        let reference = run(false, segmentA)
        let candidate = run(true, segmentB)
        guard reference.count == 3, candidate.count == 3 else { return false }
        eval(reference + candidate)
        func bits(_ x: MLXArray) -> [UInt16] { x.view(dtype: .uint16).asArray(UInt16.self) }
        return bits(reference[0]) == bits(candidate[0])
            && reference[1].asArray(Int32.self) == candidate[1].asArray(Int32.self)
            && reference[2].asArray(Int32.self) == candidate[2].asArray(Int32.self)
            && bits(segmentA) == bits(segmentB)
    }

    /// One window of the fused q/k self-check: `prepare` (the q/k norm and
    /// rope launch) + `verifyKernel` against the fused launch on the raw
    /// projections (separate segment copies), bit for bit.
    private static func checkPrework(
        dtype: DType, width qL: Int, keys n: Int, seed: UInt64, magnitude: Float,
        queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float, rotaryDim: Int,
        prepare: (MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?,
        use16K: Bool = false, useW3: Bool = false
    ) -> Bool {
        let kvH = 2
        let qH = 16
        let frontier = n - qL
        let rowPages = (n + pageSize - 1) / pageSize
        let segmentPages = rowPages + 3
        let bound0 = 5
        let valueOffset = segmentPages * kvH * pageSize * headDim
        let order = MLXRandom.randInt(
            Int32(0) ..< Int32(1 << 30), [segmentPages - 1], key: MLXRandom.key(seed + 7)
        ).asArray(Int32.self)
        let localPages = (1 ..< segmentPages).sorted { order[$0 - 1] < order[$1 - 1] }
        let table = MLXArray(localPages.prefix(rowPages).map { Int32($0 + bound0) })
        func segment() -> MLXArray {
            MLXRandom.normal([2 * valueOffset], key: MLXRandom.key(seed + 1)).asType(dtype)
        }
        let segmentA = segment()
        let segmentB = segment()
        // The model's q projection is the first half of each head's row.
        let rawQueries =
            (MLXRandom.normal([1, qL, qH, 2 * headDim], key: MLXRandom.key(seed + 2)) * magnitude)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let rawKeys =
            (MLXRandom.normal([1, qL, kvH, headDim], key: MLXRandom.key(seed + 3)) * 3)
            .asType(dtype)
        let values = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(seed + 4))
            .asType(dtype)
        let gate =
            (MLXRandom.normal([1, qL, qH, 2 * headDim], key: MLXRandom.key(seed + 5)) * 2)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let offsets = MLXArray([Int32(frontier)])
        let meta = MLXArray([Int32(n), Int32(frontier), Int32(qL), Int32(bound0)])
        let vbase = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
        let previous = MLXArray([Int32(3)])
        let scale = MLXArray([Float(1.0 / 16.0)])
        eval(segmentA, segmentB, table, rawQueries, rawKeys, values, gate)
        guard let prepared = prepare(rawQueries, rawKeys, offsets) else { return false }
        let reference = launch(
            dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: false)([
                prepared.queries, prepared.keys, values, gate, segmentA, table, offsets, meta,
                vbase, previous, scale,
            ])
        let candidate = launch(
            dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: true,
            rotaryDim: rotaryDim, use16K: use16K, useW3: useW3)([
                rawQueries, rawKeys, values, gate, segmentB, table, offsets, meta, vbase,
                previous, scale, queryNorm, keyNorm, cachedScale(eps), cachedScale(logBase),
            ])
        guard reference.count == 3, candidate.count == 3 else { return false }
        eval(reference + candidate)
        func bits(_ x: MLXArray) -> [UInt16] { x.view(dtype: .uint16).asArray(UInt16.self) }
        return bits(reference[0]) == bits(candidate[0])
            && reference[1].asArray(Int32.self) == candidate[1].asArray(Int32.self)
            && reference[2].asArray(Int32.self) == candidate[2].asArray(Int32.self)
            && bits(segmentA) == bits(segmentB)
    }

    /// Load-time self-check of the fused q/k launch (after `preCheckFast`
    /// passed for `dtype`): the widths and row lengths of `preCheckFast`, two
    /// magnitudes, the model's own norm weights. Returns whether it matched;
    /// a mismatch keeps the separate q/k launch.
    static func preCheckPrework(
        dtype: DType, queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float,
        rotaryDim: Int,
        prepare: (MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?
    ) -> Bool? {
        guard preworkEnabled, fastActive(dtype), rotaryDim == 64,
            queryNorm.ndim == 1, queryNorm.dim(0) == headDim,
            keyNorm.ndim == 1, keyNorm.dim(0) == headDim
        else { return nil }
        let cases: [(width: Int, keys: Int)] = [
            (4, 600), (4, 642), (4, maximumKeys), (4, 37), (4, 5),
            (3, 515), (3, 649), (3, 34), (2, 640), (2, 529), (2, 3),
        ]
        var same = true
        for (index, c) in cases.enumerated() where same {
            for (seed, magnitude) in [(UInt64(71), Float(1)), (UInt64(73), Float(6))] where same {
                same = checkPrework(
                    dtype: dtype, width: c.width, keys: c.keys,
                    seed: seed + UInt64(16 * index), magnitude: magnitude,
                    queryNorm: queryNorm, keyNorm: keyNorm, eps: eps, logBase: logBase,
                    rotaryDim: rotaryDim, prepare: prepare)
            }
        }
        cacheLock.withLock { preworkVerdicts[dtype] = same }
        if same && sdpa16KMode != "off" {
            var same16 = true
            for (index, c) in cases.enumerated() where same16 {
                for (seed, magnitude) in [(UInt64(71), Float(1)), (UInt64(73), Float(6))] where same16 {
                    same16 = checkPrework(
                        dtype: dtype, width: c.width, keys: c.keys,
                        seed: seed + UInt64(16 * index), magnitude: magnitude,
                        queryNorm: queryNorm, keyNorm: keyNorm, eps: eps, logBase: logBase,
                        rotaryDim: rotaryDim, prepare: prepare, use16K: true)
                }
            }
            let use16 = same16 && (sdpa16KMode == "force" || fast16KActive(dtype))
            cacheLock.withLock { prework16KVerdicts[dtype] = use16 }
        }
        return same
    }

    /// Width-3 rows of the fast checks plus a long row and a two-key row.
    private static let w3Cases: [Int] = [515, 649, 34, maximumKeys, 5]

    /// The width-3 H1 U1 form of one launch kind against the verify launch, bit for bit
    /// (output, fence, next offsets, written segment), two magnitudes per row. `prework`
    /// checks the fused q/k form. Records nothing; nil when it does not apply.
    static func checkW3(
        dtype: DType, prework: Qwen4PagedVerifySDPA.W3Norms?,
        prepare: ((MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?)?
    ) -> Bool? {
        guard w3H1U1Requested, fastActive(dtype) else { return nil }
        if prework != nil { guard preworkActive(dtype), prepare != nil else { return nil } }
        var same = true
        for (index, keys) in w3Cases.enumerated() where same {
            for (seed, magnitude) in [(UInt64(91), Float(1)), (UInt64(93), Float(6))] where same {
                if let p = prework, let prepare {
                    same = checkPrework(
                        dtype: dtype, width: 3, keys: keys, seed: seed + UInt64(16 * index),
                        magnitude: magnitude, queryNorm: p.queryNorm, keyNorm: p.keyNorm,
                        eps: p.eps, logBase: p.logBase, rotaryDim: p.rotaryDim, prepare: prepare,
                        use16K: prework16KActive(dtype), useW3: true)
                } else {
                    same = checkFast(
                        dtype: dtype, width: 3, keys: keys, seed: seed + UInt64(16 * index),
                        magnitude: magnitude, use16K: fast16KActive(dtype), useW3: true)
                }
            }
        }
        return same
    }

    /// Race inputs at width 3 (rows 560, 613, 642): `run(alternative, i)` runs the selected
    /// fast launch when `alternative`, the H1 U1 form otherwise; one output each.
    static func w3RaceRun(
        dtype: DType, prework: Qwen4PagedVerifySDPA.W3Norms?
    ) -> (Bool, Int) -> [MLXArray] {
        let kvH = 2, qH = 16, qL = 3
        var cases = [[MLXArray]]()
        for (i, n) in [560, 613, 642].enumerated() {
            let frontier = n - qL
            let rowPages = (n + pageSize - 1) / pageSize, segPages = rowPages + 3, bound0 = 5
            let vo = segPages * kvH * pageSize * headDim
            let s = UInt64(0x5333_7000 + 8 * i)
            let tab = MLXArray((1 ... rowPages).map { Int32($0 + bound0) })
            let meta = MLXArray([Int32(n), Int32(frontier), Int32(qL), Int32(bound0)])
            let off = MLXArray([Int32(frontier)]), prev = MLXArray([Int32(3)])
            let v = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(s + 2)).asType(dtype)
            let g = MLXRandom.normal([1, qL, qH, headDim], key: MLXRandom.key(s + 3)).asType(dtype)
            let seg = MLXRandom.normal([2 * vo], key: MLXRandom.key(s + 4)).asType(dtype)
            if let p = prework {
                let xq = (MLXRandom.normal([1, qL, qH, 2 * headDim], key: MLXRandom.key(s)))
                    .asType(dtype)[0..., 0..., 0..., ..<headDim]
                let xk = MLXRandom.normal([1, qL, kvH, headDim], key: MLXRandom.key(s + 1)).asType(dtype)
                cases.append([
                    xq, xk, v, g, seg, tab, off, meta, cachedVBase(vo), prev, cachedScale(1.0 / 16.0),
                    p.queryNorm, p.keyNorm, cachedScale(p.eps), cachedScale(p.logBase),
                ])
            } else {
                let q = MLXRandom.normal([1, qH, qL, headDim], key: MLXRandom.key(s)).asType(dtype)
                let k = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(s + 1)).asType(dtype)
                cases.append([q, k, v, g, seg, tab, off, meta, cachedVBase(vo), prev, cachedScale(1.0 / 16.0)])
            }
        }
        eval(cases.flatMap { $0 })
        let rot = prework?.rotaryDim ?? 0
        let selected = launch(
            dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: true,
            rotaryDim: rot, useW3: false)
        let w3 = launch(
            dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: true,
            rotaryDim: rot, useW3: true)
        return { alternative, i in
            let out = (alternative ? selected : w3)(cases[i % cases.count])
            return out.isEmpty ? [] : [out[0]]
        }
    }

    static func setW3(_ dtype: DType, prework: Bool, on: Bool) {
        cacheLock.withLock { w3Verdicts["\(dtype)/\(prework)"] = on }
    }

    private static func raceFast16K(dtype: DType) -> (won: Bool, ratio: Double) {
        let kvH = 2, qH = 16, qL = 4, n = 642, frontier = n - qL, segs = 6
        let rowPages = (n + pageSize - 1) / pageSize, segPages = rowPages + 3, bound0 = 5
        let vo = segPages * kvH * pageSize * headDim
        let tab = MLXArray((1 ... rowPages).map { Int32($0 + bound0) })
        let meta = MLXArray([Int32(n), Int32(frontier), Int32(qL), Int32(bound0)])
        let off = MLXArray([Int32(frontier)]), vbase = cachedVBase(vo), prev = MLXArray([Int32(3)])
        let sc = cachedScale(1.0 / 16.0)
        var cases = [[MLXArray]]()
        for i in 0 ..< segs {
            let s = UInt64(0x5331_6000 + 8 * i)
            let q = MLXRandom.normal([1, qH, qL, headDim], key: MLXRandom.key(s)).asType(dtype)
            let k = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(s + 1)).asType(dtype)
            let v = MLXRandom.normal([1, kvH, qL, headDim], key: MLXRandom.key(s + 2)).asType(dtype)
            let g = MLXRandom.normal([1, qL, qH, headDim], key: MLXRandom.key(s + 3)).asType(dtype)
            let seg = MLXRandom.normal([2 * vo], key: MLXRandom.key(s + 4)).asType(dtype)
            cases.append([q, k, v, g, seg, tab, off, meta, vbase, prev, sc])
        }
        eval(cases.flatMap { $0 })
        let lBase = launch(dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: true, use16K: false)
        let l16K = launch(dtype: dtype, kvH: kvH, qH: qH, qL: qL, verifyPlan: true, fast: true, use16K: true)
        func sweep(_ alt: Bool) -> Double {
            let l = alt ? l16K : lBase
            let t0 = DispatchTime.now().uptimeNanoseconds
            var outs = [MLXArray]()
            for c in cases { outs.append(l(c)[0]) }
            eval(outs)
            return Double(DispatchTime.now().uptimeNanoseconds - t0)
        }
        _ = sweep(false); _ = sweep(true)
        var ratios = [Double]()
        for t in 0 ..< 12 {
            let af = t % 2 == 1
            let a = sweep(af), b = sweep(!af)
            if a > 0 && b > 0 { ratios.append(af ? a / b : b / a) }
        }
        guard !ratios.isEmpty else { return (false, 1.0) }
        let med = ratios.sorted()[ratios.count / 2]
        return (med < 0.985, med)
    }

    /// One paired-8 self-check case: ONE `pair8VerifyKernel` launch against TWO
    /// sequential 4-row `verifyKernel` launches on identical inputs (separate
    /// segment copies), verifying 0-ULP bit equality across all 8 output rows,
    /// both next offsets, and the entire written KV segment buffer.
    private static func checkPair8(
        dtype: DType, frontier: Int, seed: UInt64, magnitude: Float
    ) -> Bool {
        let kvH = 2
        let qH = 16
        let totalKeys = frontier + 8
        let rowPages = (totalKeys + pageSize - 1) / pageSize
        let segmentPages = rowPages + 3
        let bound0 = 5
        let valueOffset = segmentPages * kvH * pageSize * headDim
        let order = MLXRandom.randInt(
            Int32(0) ..< Int32(1 << 30), [segmentPages - 1], key: MLXRandom.key(seed + 7)
        ).asArray(Int32.self)
        let localPages = (1 ..< segmentPages).sorted { order[$0 - 1] < order[$1 - 1] }
        let table = MLXArray(localPages.prefix(rowPages).map { Int32($0 + bound0) })
        func makeSegment() -> MLXArray {
            MLXRandom.normal([2 * valueOffset], key: MLXRandom.key(seed + 1)).asType(dtype)
        }
        let segmentRef = makeSegment()
        let segmentCand = makeSegment()
        let queries =
            (MLXRandom.normal([1, qH, 8, headDim], key: MLXRandom.key(seed + 2)) * magnitude)
            .asType(dtype)
        let keys = MLXRandom.normal([1, kvH, 8, headDim], key: MLXRandom.key(seed + 3)).asType(dtype)
        let values = MLXRandom.normal([1, kvH, 8, headDim], key: MLXRandom.key(seed + 4)).asType(dtype)
        let gate =
            (MLXRandom.normal([1, 8, qH, 2 * headDim], key: MLXRandom.key(seed + 5)) * 2)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let offsetsA = MLXArray([Int32(frontier)])
        let metaA = MLXArray([Int32(frontier + 4), Int32(frontier), Int32(4), Int32(bound0)])
        let metaB = MLXArray([Int32(frontier + 8), Int32(frontier + 4), Int32(4), Int32(bound0)])
        let meta8 = MLXArray([Int32(frontier + 8), Int32(frontier), Int32(8), Int32(bound0)])
        let vbase = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
        let prev = MLXArray([Int32(3)])
        let scale = MLXArray([Float(1.0 / 16.0)])
        eval(segmentRef, segmentCand, table, queries, keys, values, gate)

        let refLaunch = launch(dtype: dtype, kvH: kvH, qH: qH, qL: 4, verifyPlan: true, fast: false)
        let refA = refLaunch([
            queries[0..., 0..., 0 ..< 4, 0...], keys[0..., 0..., 0 ..< 4, 0...],
            values[0..., 0..., 0 ..< 4, 0...], gate[0..., 0 ..< 4, 0..., 0...],
            segmentRef, table, offsetsA, metaA, vbase, prev, scale,
        ])
        guard refA.count == 3 else { return false }
        let refB = refLaunch([
            queries[0..., 0..., 4 ..< 8, 0...], keys[0..., 0..., 4 ..< 8, 0...],
            values[0..., 0..., 4 ..< 8, 0...], gate[0..., 4 ..< 8, 0..., 0...],
            segmentRef, table, refA[2], metaB, vbase, refA[1], scale,
        ])
        guard refB.count == 3 else { return false }
        let cand = pair8Launch(dtype: dtype)([
            queries, keys, values, gate, segmentCand, table, offsetsA, meta8, vbase, prev, scale,
        ])
        guard cand.count == 5 else { return false }
        let refOut = concatenated([refA[0], refB[0]], axis: 1)
        let refFloat = refOut.asType(.float32)
        eval(refOut, refFloat, refA[1], refA[2], refB[1], refB[2], cand[0], cand[1], cand[2], cand[3], cand[4])
        let refVals = refFloat.asArray(Float.self)
        let gotSums = cand[4].asArray(Float.self)
        guard refVals.count == gotSums.count * 8 else { return false }
        for idx in 0 ..< gotSums.count {
            var s: Float = 0.0
            let base = idx * 8
            for j in 0 ..< 8 { s += refVals[base + j] }
            if s.bitPattern != gotSums[idx].bitPattern { return false }
        }
        func bits(_ x: MLXArray) -> [UInt16] { x.view(dtype: .uint16).asArray(UInt16.self) }
        return bits(refOut) == bits(cand[0])
            && refA[2].asArray(Int32.self) == cand[2].asArray(Int32.self)
            && refB[2].asArray(Int32.self) == cand[3].asArray(Int32.self)
            && bits(segmentRef) == bits(segmentCand)
    }

    /// Load-time 0-ULP bit self-check of the paired 8-row QSA SDPA launch against
    /// two sequential 4-row `verifyKernel` launches. Independent of `fastVerdicts`.
    static func preCheckPair8(dtypes: [DType]) -> (checked: Int, failed: Int) {
        guard isEnabled, pair8Enabled, Device.defaultDevice().deviceType == .gpu else { return (0, 0) }
        let frontiers = [0, 1, 13, 33, 509, 636, maximumKeys - 8]
        var checked = 0
        var failed = 0
        for dtype in Set(dtypes) where dtype == .bfloat16 || dtype == .float16 {
            var same = true
            for (index, frontier) in frontiers.enumerated() where same {
                for (seed, magnitude) in [(UInt64(91), Float(1)), (UInt64(93), Float(6))] where same {
                    same = checkPair8(
                        dtype: dtype, frontier: frontier,
                        seed: seed + UInt64(16 * index), magnitude: magnitude)
                }
            }
            cacheLock.withLock { pair8Verdicts[dtype] = same }
            FileHandle.standardError.write(Data(
                "[qwen4-sdpa-pair8] \(dtype) (pipe=true): \(same ? "bit-exact, enabled" : "MISMATCH, disabled")\n"
                    .utf8))
            checked += 1
            if !same { failed += 1 }
        }
        return (checked, failed)
    }

    private static func checkPair8QK(
        dtype: DType, frontier: Int, seed: UInt64, magnitude: Float,
        queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float, form: Int = 0,
        prepare: (MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?
    ) -> Bool {
        let kvH = 2, qH = 16, totalKeys = frontier + 8
        let rowPages = (totalKeys + pageSize - 1) / pageSize
        let segmentPages = rowPages + 3, bound0 = 5
        let valueOffset = segmentPages * kvH * pageSize * headDim
        let order = MLXRandom.randInt(
            Int32(0) ..< Int32(1 << 30), [segmentPages - 1], key: MLXRandom.key(seed + 7)
        ).asArray(Int32.self)
        let localPages = (1 ..< segmentPages).sorted { order[$0 - 1] < order[$1 - 1] }
        let table = MLXArray(localPages.prefix(rowPages).map { Int32($0 + bound0) })
        func makeSegment() -> MLXArray {
            MLXRandom.normal([2 * valueOffset], key: MLXRandom.key(seed + 1)).asType(dtype)
        }
        let segmentRef = makeSegment(), segmentCand = makeSegment()
        let rawQueries =
            (MLXRandom.normal([1, 8, qH, 2 * headDim], key: MLXRandom.key(seed + 2)) * magnitude)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let rawKeys =
            (MLXRandom.normal([1, 8, kvH, headDim], key: MLXRandom.key(seed + 3)) * 3)
            .asType(dtype)
        let values = MLXRandom.normal([1, 8, kvH, headDim], key: MLXRandom.key(seed + 4))
            .asType(dtype).transposed(0, 2, 1, 3)
        let gate =
            (MLXRandom.normal([1, 8, qH, 2 * headDim], key: MLXRandom.key(seed + 5)) * 2)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let offsets = MLXArray([Int32(frontier)])
        let meta8 = MLXArray([Int32(frontier + 8), Int32(frontier), Int32(8), Int32(bound0)])
        let vbase = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
        let previous = MLXArray([Int32(3)]), scale = MLXArray([Float(1.0 / 16.0)])
        eval(segmentRef, segmentCand, table, rawQueries, rawKeys, values, gate)
        guard let prepared = prepare(rawQueries, rawKeys, offsets) else { return false }
        let reference = pair8Launch(dtype: dtype)([
            prepared.queries, prepared.keys, values, gate, segmentRef, table, offsets, meta8,
            vbase, previous, scale,
        ])
        let candidate = pair8QKLaunch(dtype: dtype, form: form)([
            rawQueries, rawKeys, values, gate, segmentCand, table, offsets, meta8, vbase,
            previous, scale, queryNorm, keyNorm, cachedScale(eps), cachedScale(logBase),
        ])
        guard reference.count == 5, candidate.count == 5 else { return false }
        eval(reference + candidate)
        func bits(_ x: MLXArray) -> [UInt16] { x.view(dtype: .uint16).asArray(UInt16.self) }
        func words(_ x: MLXArray) -> [UInt32] { x.view(dtype: .uint32).asArray(UInt32.self) }
        return bits(reference[0]) == bits(candidate[0])
            && reference[1].asArray(Int32.self) == candidate[1].asArray(Int32.self)
            && reference[2].asArray(Int32.self) == candidate[2].asArray(Int32.self)
            && reference[3].asArray(Int32.self) == candidate[3].asArray(Int32.self)
            && words(reference[4]) == words(candidate[4])
            && bits(segmentRef) == bits(segmentCand)
    }

    static func preCheckPair8QK(
        dtype: DType, queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float,
        rotaryDim: Int,
        prepare: (MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?
    ) -> Bool? {
        guard pair8QKEnabled, pair8Active(dtype), rotaryDim == 64,
            queryNorm.ndim == 1, queryNorm.dim(0) == headDim,
            keyNorm.ndim == 1, keyNorm.dim(0) == headDim
        else { return nil }
        let frontiers = [0, 1, 13, 33, 509, 636, maximumKeys - 8]
        func exact(_ form: Int) -> Bool {
            for (index, frontier) in frontiers.enumerated() {
                for (seed, magnitude) in [(UInt64(61), Float(1)), (UInt64(63), Float(6))] {
                    guard checkPair8QK(
                        dtype: dtype, frontier: frontier, seed: seed + UInt64(16 * index),
                        magnitude: magnitude, queryNorm: queryNorm, keyNorm: keyNorm, eps: eps,
                        logBase: logBase, form: form, prepare: prepare)
                    else { return false }
                }
            }
            return true
        }
        let same = exact(0)
        cacheLock.withLock { pair8QKVerdicts[dtype] = same; pair8QKForm[dtype] = 0 }
        if same, pair8RegQEnabled {
            let forms = pair8RegQ.keys.sorted().filter(exact)
            let (best, note) = racePair8RegQ(
                dtype: dtype, forms: forms, queryNorm: queryNorm, keyNorm: keyNorm, eps: eps,
                logBase: logBase)
            cacheLock.withLock { pair8QKForm[dtype] = best }
            FileHandle.standardError.write(Data(
                "[qwen4-sdpa-pair8-regq] \(dtype) bit-exact \(forms.count)/\(pair8RegQ.count): \(note) -> \(pair8RegQ[best]?.name ?? "threadgroup")\n".utf8))
        }
        if same, pair8PrefetchEnabled {
            let chosen = cacheLock.withLock { pair8QKForm[dtype] ?? 0 }
            let pfSame = (try? withError { error -> Bool in
                let pfBuf = MLXArray.zeros([2048, 1024], dtype: .uint32)
                let frontier = 33
                let pages = (frontier + 8 + pageSize - 1) / pageSize + 2
                let table = MLXArray((0 ..< pages).map { Int32($0 + 1) }, [pages])
                let segA = MLXArray.zeros([pages + 1, 2, 2, pageSize, headDim], dtype: dtype)
                let segB = segA + 0
                let vbase = MLXArray([Int64(segA.size / 2), 0, 0, 0, 0, 0, 0, 0])
                let qRaw = MLXRandom.normal([1, 8, 16, headDim], key: MLXRandom.key(0x5344_5001)).asType(dtype)
                let kRaw = MLXRandom.normal([1, 8, 2, headDim], key: MLXRandom.key(0x5344_5002)).asType(dtype)
                let v = MLXRandom.normal([1, 2, 8, headDim], key: MLXRandom.key(0x5344_5003)).asType(dtype)
                let gate = MLXRandom.normal([1, 8, 16, headDim], key: MLXRandom.key(0x5344_5004)).asType(dtype)
                let offsets = MLXArray([Int32(frontier)])
                let meta8 = MLXArray([Int32(frontier + 8), Int32(frontier), Int32(8), Int32(0)])
                let fence = MLXArray([Int32(3)])
                let sc = cachedScale(1.0 / sqrt(Float(headDim)))
                let inputsA = [qRaw, kRaw, v, gate, segA, table, offsets, meta8, vbase, fence, sc, queryNorm, keyNorm, cachedScale(eps), cachedScale(logBase)]
                let inputsB = [qRaw, kRaw, v, gate, segB, table, offsets, meta8, vbase, fence, sc, queryNorm, keyNorm, cachedScale(eps), cachedScale(logBase), pfBuf]
                let refOut = pair8QKLaunch(dtype: dtype, form: chosen)(inputsA)
                let pfOut = pair8QKPrefetchLaunch(dtype: dtype, form: chosen)(inputsB)
                guard refOut.count == 5, pfOut.count == 6 else { return false }
                try checkedEval(refOut + pfOut + [segA, segB])
                try error.check()
                func bits(_ x: MLXArray) -> [UInt16] { x.view(dtype: .uint16).asArray(UInt16.self) }
                func words(_ x: MLXArray) -> [UInt32] { x.view(dtype: .uint32).asArray(UInt32.self) }
                return bits(refOut[0]) == bits(pfOut[0])
                    && refOut[1].asArray(Int32.self) == pfOut[1].asArray(Int32.self)
                    && refOut[2].asArray(Int32.self) == pfOut[2].asArray(Int32.self)
                    && refOut[3].asArray(Int32.self) == pfOut[3].asArray(Int32.self)
                    && words(refOut[4]) == words(pfOut[4])
                    && bits(segA) == bits(segB)
            }) ?? false
            cacheLock.withLock { pair8PrefetchVerified[dtype] = pfSame }
            FileHandle.standardError.write(Data(
                "[qwen4-sdpa-pair8-prefetch] \(dtype) form \(chosen) 8-core SLC prefetch: \(pfSame ? "bit-exact, served" : "MISMATCH, off")\n".utf8))
        }
        return same
    }

    /// Times each register form against the threadgroup form on eight segments read in turn,
    /// alternating the order. A form is served below 0.985 of the time, the fastest first.
    private static func racePair8RegQ(
        dtype: DType, forms: [Int], queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float
    ) -> (form: Int, note: String) {
        let kvH = 2, qH = 16, frontier = 640, segs = 8, bound0 = 5
        let rowPages = (frontier + 8 + pageSize - 1) / pageSize
        let vo = (rowPages + 3) * kvH * pageSize * headDim
        let shared = [
            MLXArray((1 ... rowPages).map { Int32($0 + bound0) }), MLXArray([Int32(frontier)]),
            MLXArray([Int32(frontier + 8), Int32(frontier), Int32(8), Int32(bound0)]),
            cachedVBase(vo), MLXArray([Int32(3)]), cachedScale(1.0 / 16.0), queryNorm, keyNorm,
            cachedScale(eps), cachedScale(logBase),
        ]
        let cases = (0 ..< segs).map { i -> [MLXArray] in
            func noise(_ shape: [Int], _ k: Int) -> MLXArray {
                MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0x5338_0000 + 8 * i + k))).asType(dtype)
            }
            return [
                noise([1, 8, qH, headDim], 0), noise([1, 8, kvH, headDim], 1),
                noise([1, kvH, 8, headDim], 2), noise([1, 8, qH, headDim], 3), noise([2 * vo], 4),
            ] + shared
        }
        eval(cases.flatMap { $0 })
        func sweep(_ form: Int) -> Double {
            let l = pair8QKLaunch(dtype: dtype, form: form)
            let t0 = DispatchTime.now().uptimeNanoseconds
            eval(cases.compactMap { l($0).first })
            return Double(max(DispatchTime.now().uptimeNanoseconds - t0, 1))
        }
        var best = (form: 0, ratio: 0.985), notes = [String]()
        for form in forms {
            _ = sweep(0); _ = sweep(form)
            let ratios = (0 ..< 12).map { t -> Double in
                let first = t % 2 == 1
                let a = sweep(first ? form : 0), b = sweep(first ? 0 : form)
                return first ? a / b : b / a
            }.sorted()
            notes.append(String(format: "%@=%.4f", pair8RegQ[form]?.name ?? "", ratios[6]))
            if ratios[6] < best.ratio { best = (form, ratios[6]) }
        }
        return (best.form, notes.joined(separator: ", "))
    }

    /// Load-time self-check of the fast verify launch at every width it
    /// serves (2 to 4 rows) for each of `dtypes`: short and long rows, windows
    /// that cross a page, the longest row, two input magnitudes. Returns
    /// (dtypes checked, failed); a failed dtype keeps `verifyKernel`.
    static func preCheckFast(dtypes: [DType]) -> (checked: Int, failed: Int) {
        guard isEnabled, fastEnabled, Device.defaultDevice().deviceType == .gpu else { return (0, 0) }
        let cases: [(width: Int, keys: Int)] = [
            (4, 600), (4, 642), (4, maximumKeys), (4, 37), (4, 5),
            (3, 515), (3, 649), (3, 34), (2, 640), (2, 529), (2, 3),
        ]
        var checked = 0
        var failed = 0
        for dtype in Set(dtypes) where dtype == .bfloat16 || dtype == .float16 {
            var same = true
            for (index, c) in cases.enumerated() where same {
                for (seed, magnitude) in [(UInt64(41), Float(1)), (UInt64(43), Float(6))] where same {
                    same = checkFast(
                        dtype: dtype, width: c.width, keys: c.keys,
                        seed: seed + UInt64(16 * index), magnitude: magnitude)
                }
            }
            cacheLock.withLock { fastVerdicts[dtype] = same }
            if same && sdpa16KMode != "off" {
                var same16 = true
                for (index, c) in cases.enumerated() where same16 {
                    for (seed, magnitude) in [(UInt64(41), Float(1)), (UInt64(43), Float(6))] where same16 {
                        same16 = checkFast(
                            dtype: dtype, width: c.width, keys: c.keys,
                            seed: seed + UInt64(16 * index), magnitude: magnitude, use16K: true)
                    }
                }
                if same16 {
                    if sdpa16KMode == "force" {
                        cacheLock.withLock { fast16KVerdicts[dtype] = true }
                        FileHandle.standardError.write(Data("[qwen4-sdpa-16k] \(dtype): bit-exact, forced\n".utf8))
                    } else {
                        let r = raceFast16K(dtype: dtype)
                        cacheLock.withLock { fast16KVerdicts[dtype] = r.won }
                        FileHandle.standardError.write(Data(
                            String(format: "[qwen4-sdpa-16k] %@: bit-exact, ratio=%.4f (%@)\n",
                                   "\(dtype)", r.ratio, r.won ? "on" : "kept 25.6k").utf8))
                    }
                } else {
                    FileHandle.standardError.write(Data("[qwen4-sdpa-16k] \(dtype): MISMATCH, off\n".utf8))
                }
            }
            checked += 1
            if !same { failed += 1 }
        }
        if pair8Enabled { _ = preCheckPair8(dtypes: dtypes) }
        for dtype in Set(dtypes) where dtype == .bfloat16 || dtype == .float16 {
            preCheckWide(dtype: dtype)
        }
        return (checked, failed)
    }

    private static func checkWide(
        dtype: DType, width: Int, frontier: Int, seed: UInt64, magnitude: Float, vast: Bool = false,
        candLaunch: WidePlan
    ) -> Bool {
        let kvH = 2, qH = 16
        let rowPages = (frontier + width + pageSize - 1) / pageSize
        let segmentPages = rowPages + 3
        let bound0 = 5
        let valueOffset = segmentPages * kvH * pageSize * headDim
        let order = MLXRandom.randInt(
            Int32(0) ..< Int32(1 << 30), [segmentPages - 1], key: MLXRandom.key(seed + 7)
        ).asArray(Int32.self)
        let localPages = (1 ..< segmentPages).sorted { order[$0 - 1] < order[$1 - 1] }
        let table = MLXArray(localPages.prefix(rowPages).map { Int32($0 + bound0) })
        // `vast`: key 100 scores 50 above every other key, and FP32 overflows on one side only. Components 0 to 8: 2^15 times its value.
        // Components 16 to 23: keys 112 and 144, a class of nearly no weight, whose own sum is infinite before its factor.
        func makeSeg() -> MLXArray {
            let noise = MLXRandom.normal([2 * valueOffset], key: MLXRandom.key(seed + 1))
            guard vast else { return noise.asType(dtype) }
            var cells = [Float](repeating: 0, count: valueOffset) + noise.asArray(Float.self)[valueOffset...]
            func put(_ key: Int, _ part: Int, _ d: Int, _ x: Float) {
                for h in 0 ..< kvH { cells[part * valueOffset + ((localPages[key / pageSize] * kvH + h) * pageSize + key % pageSize) * headDim + d] = x }
            }
            for d in 0 ..< headDim { put(100, 0, d, 3.125) }
            for c in 0 ..< 9 { put(100, 1, c, Float(sign: .plus, exponent: 113 + c, significand: 1)) }
            for c in 0 ..< 8 {
                put(100, 1, 16 + c, Float(sign: .plus, exponent: 105 + c, significand: 1))
                for key in [112, 144] { put(key, 1, 16 + c, 0x1.8p127) }
            }
            return MLXArray(cells).asType(dtype)
        }
        let segRef = makeSeg(), segCand = makeSeg()
        let q = vast ? MLXArray.ones([1, qH, width, headDim], dtype: dtype)
            : (MLXRandom.normal([1, qH, width, headDim], key: MLXRandom.key(seed + 2)) * magnitude).asType(dtype)
        let k = vast ? MLXArray.zeros([1, kvH, width, headDim], dtype: dtype)
            : MLXRandom.normal([1, kvH, width, headDim], key: MLXRandom.key(seed + 3)).asType(dtype)
        let v = MLXRandom.normal([1, kvH, width, headDim], key: MLXRandom.key(seed + 4)).asType(dtype)
        let gate = (MLXRandom.normal([1, width, qH, 2 * headDim], key: MLXRandom.key(seed + 5)) * 2)
            .asType(dtype)[0..., 0..., 0..., ..<headDim]
        let vbase = MLXArray([Int64(valueOffset), 0, 0, 0, 0, 0, 0, 0])
        let prev = MLXArray([Int32(3)])
        let scale = MLXArray([Float(1.0 / 16.0)])
        return (try? withError { error -> Bool in
            try checkedEval(segRef, segCand, table, q, k, v, gate)
            let refLaunch = launch(dtype: dtype, kvH: kvH, qH: qH, qL: 4, verifyPlan: true, fast: false)
            var refOuts: [MLXArray] = []
            var fence = prev, offsets = MLXArray([Int32(frontier)])
            for w in 0 ..< width / 4 {
                let rows = (4 * w) ..< (4 * w + 4), start = frontier + 4 * w
                let meta = MLXArray([Int32(start + 4), Int32(start), Int32(4), Int32(bound0)])
                let ref = refLaunch([
                    q[0..., 0..., rows, 0...], k[0..., 0..., rows, 0...],
                    v[0..., 0..., rows, 0...], gate[0..., rows, 0..., 0...],
                    segRef, table, offsets, meta, vbase, fence, scale,
                ])
                guard ref.count == 3 else { return false }
                refOuts.append(ref[0]); fence = ref[1]; offsets = ref[2]
            }
            let meta = MLXArray([Int32(frontier + width), Int32(frontier), Int32(width), Int32(bound0)])
            let cand = candLaunch([q, k, v, gate, segCand, table, MLXArray([Int32(frontier)]), meta, vbase, prev, scale])
            guard cand.count == 3 || cand.count == 5 else { return false }
            let refOut = concatenated(refOuts, axis: 1), refFloat = refOut.asType(.float32)
            try error.check()
            try checkedEval([refOut, refFloat, offsets] + cand)
            if cand.count == 5 {
                let vals = refFloat.asArray(Float.self), sums = cand[4].asArray(Float.self)
                guard vals.count == sums.count * 8 else { return false }
                for idx in 0 ..< sums.count {
                    var tot: Float = 0
                    for j in 0 ..< 8 { tot += vals[idx * 8 + j] }
                    if tot.bitPattern != sums[idx].bitPattern { return false }
                }
            }
            let candOff = cand.count == 3 ? cand[2] : cand[3]
            func bits(_ x: MLXArray) -> [UInt16] { x.view(dtype: .uint16).asArray(UInt16.self) }
            return bits(refOut) == bits(cand[0])
                && offsets.asArray(Int32.self) == candOff.asArray(Int32.self)
                && bits(segRef) == bits(segCand)
        }) ?? false
    }

    private static func preCheckWide(dtype: DType) {
        guard wideEnabled else { return }
        for width in wideWidths {
            guard let stockKernel = wideStockLaunch(dtype: dtype, width: width) else {
                FileHandle.standardError.write(Data("[qwen4-sdpa-wide] W=\(width): anchors missing\n".utf8))
                continue
            }
            let stock = WidePlan(stockKernel)
            let frontiers = [1, 13, 31, 33, 509, 512, 600, 640, maximumKeys - width]
            func verifyAll(_ cand: WidePlan) -> Bool {
                for (i, f) in frontiers.enumerated() {
                    for (m, mag) in [Float(0.05), 1, 6].enumerated() {
                        if !checkWide(dtype: dtype, width: width, frontier: f,
                                      seed: 701 + UInt64(64 * width + 8 * i + m), magnitude: mag,
                                      candLaunch: cand) { return false }
                    }
                }
                return true
            }
            let same = verifyAll(stock)
            var picked = stock
            var pickName = "stock"
            if same, wideRegMode != "off" {
                // Up to 16 KiB of scratch for the lane transpose. Four
                // components per step halve the number of barrier pairs.
                let regSpecs: [(name: String, hpt: Int, qMode: Int, block: Int)] = [
                    ("h4_bf", 4, 2, 2), ("h2_f32", 2, 1, 2),
                    ("h2_bf", 2, 2, 2), ("h1_f32", 1, 1, 2),
                    ("h2_f32_r4", 2, 1, 4), ("h4_bf_r4", 4, 2, 4),
                    ("h1_f32_r4", 1, 1, 4),
                ]
                var verified = [(name: String, launch: WidePlan)]()
                for sp in regSpecs {
                    let l = wideRegLaunch(dtype: dtype, width: width, hpt: sp.hpt, qMode: sp.qMode, reduce: sp.block)
                    if verifyAll(WidePlan(l)) { verified.append((sp.name, WidePlan(l))) }
                }
                if dtype == .bfloat16,
                    ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_WIDE_FOLD"] != "0"
                {
                    // Vary the query register footprint independently of
                    // the scratch transpose. Every layout keeps the order
                    // of the four pairwise reductions for each component.
                    let folded: [(String, Int, Int, Int)] = [
                        ("h2_bf_fold1", 2, 2, 1), ("h2_bf_fold2", 2, 2, 2),
                        ("h2_f32_fold1", 2, 1, 1), ("h2_f32_fold2", 2, 1, 2),
                        ("h4_bf_fold2", 4, 2, 2), ("h2_f32_pair", 2, 1, 3),
                    ]
                    for (name, heads, mode, form) in folded {
                        let l = wideRegLaunch(
                            dtype: dtype, width: width, hpt: heads, qMode: mode, reduce: 4, foldMode: form)
                        if verifyAll(WidePlan(l)) { verified.append((name, WidePlan(l))) }
                    }
                    if ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_WIDE_TWIN"] != "0" {
                        let twin = WidePlan(wideTwinLaunch(width: width))
                        if verifyAll(twin) { verified.append(("h2_bf_twin", twin)) }
                        if wideRegMode == "race", maximumKeys <= 1024,
                            ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_QK_FRAGMENTS"] != "0",
                            verifiedOrder()
                        {
                            let plan = fragmentPlan(width: width)
                            if verifyAll(plan) { verified.append(("qk_fragments", plan)) }
                        }
                    }
                }
                if !verified.isEmpty {
                    if wideRegMode == "force" {
                        picked = verified[0].launch; pickName = verified[0].name
                    } else {
                        // Keep the race inside the same page and shuffle
                        // bounds as serving. A SIMD group sees at most 32
                        // page broadcasts. Rotate through disjoint segments.
                        let frontier = (maximumKeys - width) * 3 / 4
                        let segs = 24, kvH = 2, qH = 16
                        let rp = (frontier + width + pageSize - 1) / pageSize, sp = rp + 3
                        let vo = sp * kvH * pageSize * headDim, b0 = 5
                        let tab = MLXArray((1 ... rp).map { Int32($0 + b0) })
                        let qs = (0 ..< segs).map { MLXRandom.normal([1, qH, width, headDim], key: MLXRandom.key(UInt64(0x5345_0000 + width * 16 + $0))).asType(dtype) }
                        let ks = (0 ..< segs).map { MLXRandom.normal([1, kvH, width, headDim], key: MLXRandom.key(UInt64(0x5345_1000 + width * 16 + $0))).asType(dtype) }
                        let vs = (0 ..< segs).map { MLXRandom.normal([1, kvH, width, headDim], key: MLXRandom.key(UInt64(0x5345_2000 + width * 16 + $0))).asType(dtype) }
                        let gs = (0 ..< segs).map { MLXRandom.normal([1, width, qH, headDim], key: MLXRandom.key(UInt64(0x5345_3000 + width * 16 + $0))).asType(dtype) }
                        let ss = (0 ..< segs).map { MLXRandom.normal([2 * vo], key: MLXRandom.key(UInt64(0x5345_4000 + width * 16 + $0))).asType(dtype) }
                        let vb = MLXArray([Int64(vo), 0, 0, 0, 0, 0, 0, 0]), prev = MLXArray([Int32(3)]), sc = MLXArray([Float(1.0 / 16.0)])
                        let wM = MLXArray([Int32(frontier + width), Int32(frontier), Int32(width), Int32(b0)]), wO = MLXArray([Int32(frontier)])
                        eval(qs + ks + vs + gs + ss + [tab, vb, prev, sc, wM, wO])
                        func timeLaunch(_ l: WidePlan) -> Double {
                            var outs = [MLXArray]()
                            let t0 = DispatchTime.now().uptimeNanoseconds
                            for i in 0 ..< segs { outs.append(l([qs[i], ks[i], vs[i], gs[i], ss[i], tab, wO, wM, vb, prev, sc])[0]) }
                            eval(outs)
                            return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                        }
                        func pairedRatio(_ ref: WidePlan, _ candidate: WidePlan) -> Double {
                            _ = timeLaunch(ref); _ = timeLaunch(candidate)
                            var ratios = [Double]()
                            for tr in 0 ..< 5 {
                                let cf = tr % 2 == 1
                                let a = timeLaunch(cf ? candidate : ref)
                                let b = timeLaunch(cf ? ref : candidate)
                                ratios.append(cf ? a / max(b, 1e-6) : b / max(a, 1e-6))
                            }
                            return ratios.sorted()[2]
                        }
                        var bestRatio = 1.0
                        var raceNotes = [String]()
                        for cand in verified {
                            let med = pairedRatio(stock, cand.launch)
                            raceNotes.append(String(format: "%@=%.4f", cand.name, med))
                            if med < 0.97 && med < bestRatio {
                                // Price both extra dispatches against the current winner as well.
                                if cand.name == "qk_fragments" && pickName != "stock" {
                                    let direct = pairedRatio(picked, cand.launch)
                                    raceNotes.append(String(format: "qk_vs_%@=%.4f", pickName, direct))
                                    guard direct < 0.97 else { continue }
                                }
                                bestRatio = med; picked = cand.launch; pickName = cand.name
                            }
                        }
                        if pickName == "qk_fragments", settledWidths.contains(width), !unitsRoundToNearest {
                            raceNotes.append("qk_settled off, the units do not round to nearest")
                        } else if pickName == "qk_fragments", settledWidths.contains(width) {
                            let plan = settledPlan(width: width)
                            // Values so large that one of the two sums overflows, in each of the three sizes.
                            func vastRight(_ l: WidePlan) -> Bool {
                                [512, 600, maximumKeys - width].allSatisfy {
                                    checkWide(dtype: dtype, width: width, frontier: $0, seed: 977, magnitude: 1, vast: true, candLaunch: l)
                                }
                            }
                            // With every output left open the last launch alone has to give the bits.
                            if verifyAll(settledPlan(width: width, allOpen: true)), verifyAll(plan), vastRight(plan) {
                                // One window behind the other, as the layers of a round run, over a round's first 512 keys.
                                let at = min(frontier, 512), pages = MLXArray((1 ... (at + width + pageSize - 1) / pageSize).map { Int32($0 + b0) })
                                let window = MLXArray([Int32(at + width), Int32(at), Int32(width), Int32(b0)]), start = MLXArray([Int32(at)])
                                // Plain noise leaves 14 % of the outputs open, recorded windows about 2 %, these 3 %.
                                let sharp = qs.map { $0 * 4 }
                                eval(sharp + [pages, window, start])
                                func timeChain(_ l: WidePlan) -> Double {
                                    var outs = [MLXArray](), fence = prev
                                    let t0 = DispatchTime.now().uptimeNanoseconds
                                    for i in 0 ..< segs {
                                        let o = l([sharp[i], ks[i], vs[i], gs[i], ss[i], pages, start, window, vb, fence, sc])
                                        outs.append(o[0]); fence = o[1]
                                    }
                                    eval(outs + [fence])
                                    return Double(DispatchTime.now().uptimeNanoseconds - t0)
                                }
                                _ = timeChain(picked); _ = timeChain(plan)
                                let ratio = (0 ..< 7).map { i -> Double in
                                    let a = timeChain(i % 2 == 0 ? picked : plan), b = timeChain(i % 2 == 0 ? plan : picked)
                                    return i % 2 == 0 ? b / max(a, 1) : a / max(b, 1)
                                }.sorted()[3]
                                raceNotes.append(String(format: "qk_settled bit-exact, chained %.4f of qk_fragments", ratio))
                                if settledMode == "force" || ratio < 0.97 {
                                    picked = plan; pickName = "qk_settled"
                                    if settledProductTilesEnabled {
                                        for (sgM, tiles) in [(2, 1), (4, 1), (2, 2)] {
                                            let alt = settledPlan(width: width, sgM: sgM, tiles: tiles)
                                            guard verifyAll(alt), vastRight(alt) else {
                                                raceNotes.append("sp_m\(sgM)t\(tiles)=MISMATCH")
                                                continue
                                            }
                                            _ = timeChain(picked); _ = timeChain(alt)
                                            let rAlt = (0 ..< 7).map { i -> Double in
                                                let a = timeChain(i % 2 == 0 ? picked : alt), b = timeChain(i % 2 == 0 ? alt : picked)
                                                return i % 2 == 0 ? b / max(a, 1) : a / max(b, 1)
                                            }.sorted()[3]
                                            raceNotes.append(String(format: "sp_m%dt%d=%.4f", sgM, tiles, rAlt))
                                            if rAlt < 0.99 { picked = alt }
                                        }
                                    }
                                }
                            } else {
                                raceNotes.append("qk_settled MISMATCH, off")
                            }
                        }
                        FileHandle.standardError.write(Data(
                            "[qwen4-sdpa-wide] \(dtype) W=\(width) race(F=\(frontier)): \(raceNotes.joined(separator: ", ")) -> \(pickName)\n".utf8))
                    }
                }
            }
            cacheLock.withLock {
                wideVerdicts[WideKey(dtype: dtype, width: width)] = same
                if same {
                    let scaled = pickName == "h2_bf_twin" || pickName == "qk_fragments" || pickName == "qk_settled"
                    wideSelected[WideKey(dtype: dtype, width: width)] = (picked, scaled)
                }
            }
            FileHandle.standardError.write(Data(
                "[qwen4-sdpa-wide] \(dtype) W=\(width): \(same ? "bit-exact, enabled (\(pickName))" : "MISMATCH, off")\n".utf8))
        }
    }

    static func benchWidePair8(width: Int = 32, frontier prefix: Int? = nil, segs: Int = 12) -> (Double, Double)? {
        // Use the same fill fraction as the kernel comparison, reserving space
        // for the longest query and its equivalent sequence of 8-row launches.
        guard wideWidths.contains(width), width > 0, width % 8 == 0, segs > 0 else { return nil }
        let frontier = prefix ?? ((maximumKeys - (wideWidths.max() ?? width)) * 3 / 4)
        guard frontier >= 0, frontier <= maximumKeys - width,
            let wide = wideLaunch(dtype: .bfloat16, width: width, scale: 1.0 / 16.0)
        else { return nil }
        let p8 = pair8Launch(dtype: .bfloat16), rp = (frontier + width + pageSize - 1) / pageSize, kvH = 2, qH = 16
        let sp = rp + 3, vo = sp * kvH * pageSize * headDim, b0 = 5
        let tab = MLXArray((1 ... rp).map { Int32($0 + b0) })
        let qs = (0 ..< segs).map { MLXRandom.normal([1, qH, width, headDim], key: MLXRandom.key(UInt64(0x5344_0000 + $0))).asType(.bfloat16) }
        let ks = (0 ..< segs).map { MLXRandom.normal([1, kvH, width, headDim], key: MLXRandom.key(UInt64(0x5344_1000 + $0))).asType(.bfloat16) }
        let vs = (0 ..< segs).map { MLXRandom.normal([1, kvH, width, headDim], key: MLXRandom.key(UInt64(0x5344_2000 + $0))).asType(.bfloat16) }
        let gs = (0 ..< segs).map { MLXRandom.normal([1, width, qH, headDim], key: MLXRandom.key(UInt64(0x5344_3000 + $0))).asType(.bfloat16) }
        let ss = (0 ..< segs).map { MLXRandom.normal([2 * vo], key: MLXRandom.key(UInt64(0x5344_4000 + $0))).asType(.bfloat16) }
        let vb = MLXArray([Int64(vo), 0, 0, 0, 0, 0, 0, 0]), prev = MLXArray([Int32(3)]), sc = MLXArray([Float(1.0 / 16.0)])
        let wM = MLXArray([Int32(frontier + width), Int32(frontier), Int32(width), Int32(b0)]), wO = MLXArray([Int32(frontier)])
        let pM = (0 ..< width / 8).map { MLXArray([Int32(frontier + 8 * $0 + 8), Int32(frontier + 8 * $0), Int32(8), Int32(b0)]) }
        let pO = (0 ..< width / 8).map { MLXArray([Int32(frontier + 8 * $0)]) }
        let pS = (0 ..< segs).map { i in (0 ..< width / 8).map { c -> [MLXArray] in
            let r = (8 * c) ..< (8 * c + 8)
            return [contiguous(qs[i][0..., 0..., r, 0...]), contiguous(ks[i][0..., 0..., r, 0...]),
                    contiguous(vs[i][0..., 0..., r, 0...]), contiguous(gs[i][0..., r, 0..., 0...])]
        }}
        eval(qs + ks + vs + gs + ss + pS.flatMap { $0.flatMap { $0 } } + [tab, vb, prev, sc, wM, wO] + pM + pO)
        func run(_ isW: Bool) -> Double {
            var outs = [MLXArray]()
            let t0 = DispatchTime.now().uptimeNanoseconds
            for i in 0 ..< segs {
                if isW { outs.append(wide([qs[i], ks[i], vs[i], gs[i], ss[i], tab, wO, wM, vb, prev, sc])[0]) }
                else {
                    var f = prev
                    for c in 0 ..< width / 8 {
                        let o = p8(pS[i][c] + [ss[i], tab, pO[c], pM[c], vb, f, sc])
                        if o.count > 1 { f = o[1] }; outs.append(o[0])
                    }
                }
            }
            eval(outs)
            return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        }
        _ = run(true); _ = run(false)
        var wt = 0.0, pt = 0.0
        for it in 0 ..< 2 { if it % 2 == 0 { wt += run(true); pt += run(false) } else { pt += run(false); wt += run(true) } }
        return (wt * 0.5, pt * 0.5)
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var counts = (decode: 0, verify: 0)
    static func record(width: Int) {
        lock.withLock { if width == 1 { counts.decode += 1 } else { counts.verify += 1 } }
    }
    static func snapshot() -> (decode: Int, verify: Int) { lock.withLock { counts } }
}

/// Load-time entry of the gate lanes (`PagedDirectVectorSDPA.preCheckLanes`).
public enum CBv2SDPAGateLanes {
    public static let isEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_GATE_LANES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    public static func preCheck() throws -> Int? { try PagedDirectVectorSDPA.preCheckLanes() }
}

/// Load-time entry of the shorter verify tail (`PagedDirectVectorSDPA.preCheckTail`).
public enum CBv2SDPATail {
    public static let isEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["DARKBLOOM_QWEN4_SDPA_TAIL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    public static func preCheck() throws -> Int? { try PagedDirectVectorSDPA.preCheckTail() }
}

/// The fast verify launch's load-time self-check (`PagedDirectVectorSDPA`).
public enum Qwen4PagedVerifySDPA {
    public static func preCheck(dtypes: [DType]) -> (checked: Int, failed: Int) {
        PagedDirectVectorSDPA.preCheckFast(dtypes: dtypes)
    }

    public static func preCheckPair8(dtypes: [DType]) -> (checked: Int, failed: Int) {
        PagedDirectVectorSDPA.preCheckPair8(dtypes: dtypes)
    }

    public static func benchWidePair8(width: Int = 32) -> (Double, Double)? {
        PagedDirectVectorSDPA.benchWidePair8(width: width)
    }

    /// The fused q/k launch's self-check; nil when it does not apply.
    /// `prepare(rawQueries, rawKeys, ropeOffsets)` is the separate q/k launch.
    public static func preCheckPrework(
        dtype: DType, queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float,
        rotaryDim: Int,
        prepare: (MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?
    ) -> Bool? {
        PagedDirectVectorSDPA.preCheckPrework(
            dtype: dtype, queryNorm: queryNorm, keyNorm: keyNorm, eps: eps, logBase: logBase,
            rotaryDim: rotaryDim, prepare: prepare)
    }

    public static func preCheckPair8QK(
        dtype: DType, queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float,
        rotaryDim: Int,
        prepare: (MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?
    ) -> Bool? {
        PagedDirectVectorSDPA.preCheckPair8QK(
            dtype: dtype, queryNorm: queryNorm, keyNorm: keyNorm, eps: eps, logBase: logBase,
            rotaryDim: rotaryDim, prepare: prepare)
    }

    /// Width-3 H1 U1 fast verify (`DARKBLOOM_QWEN4_SDPA_W3_H1_U1=1`): whether it was asked for,
    /// its bit-exact check for one form (`prework` nil: separate q/k), its race inputs, and
    /// the verdict that lets it serve.
    public typealias W3Norms = (
        queryNorm: MLXArray, keyNorm: MLXArray, eps: Float, logBase: Float, rotaryDim: Int)

    public static var w3Requested: Bool { PagedDirectVectorSDPA.w3H1U1Requested }

    public static func checkW3(
        dtype: DType, prework: Qwen4PagedVerifySDPA.W3Norms?,
        prepare: ((MLXArray, MLXArray, MLXArray) -> (queries: MLXArray, keys: MLXArray)?)?
    ) -> Bool? {
        PagedDirectVectorSDPA.checkW3(dtype: dtype, prework: prework, prepare: prepare)
    }

    public static func w3RaceRun(dtype: DType, prework: Qwen4PagedVerifySDPA.W3Norms?) -> (Bool, Int) -> [MLXArray] {
        PagedDirectVectorSDPA.w3RaceRun(dtype: dtype, prework: prework)
    }

    public static func setW3(_ dtype: DType, prework: Bool, on: Bool) {
        PagedDirectVectorSDPA.setW3(dtype, prework: prework, on: on)
    }
}

/// The raw q/k projections of a verify window, for a launch that does their
/// norm and rope itself (`PagedDirectVectorSDPA`): `rawQueries [1, L, HQ, D]`
/// and `rawKeys [1, L, KVH, D]` (projection views), the norm weights and eps,
/// `logBase = log2(rope base)` and the rotary width.
public struct Qwen4QKPrework {
    public let rawQueries: MLXArray
    public let rawKeys: MLXArray
    public let queryNorm: MLXArray
    public let keyNorm: MLXArray
    public let eps: Float
    public let logBase: Float
    public let rotaryDim: Int

    public init(
        rawQueries: MLXArray, rawKeys: MLXArray, queryNorm: MLXArray, keyNorm: MLXArray,
        eps: Float, logBase: Float, rotaryDim: Int
    ) {
        self.rawQueries = rawQueries
        self.rawKeys = rawKeys
        self.queryNorm = queryNorm
        self.keyNorm = keyNorm
        self.eps = eps
        self.logBase = logBase
        self.rotaryDim = rotaryDim
    }
}
