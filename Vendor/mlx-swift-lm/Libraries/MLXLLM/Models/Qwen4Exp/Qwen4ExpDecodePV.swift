// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.

import Foundation
import MLX
import MLXLMCommon

/// The `qwen4_moe` sparse-QSA decode core (compact selected KV, at most six
/// query rows) of one request's calls (`coreApplies`), the same arithmetic in
/// less latency:
///
/// - The selected block ids go to the score and value kernels as `int32`
///   (both read them as `uint(selected[...])`), so no `uint32` cast launch.
/// - The ordered PV kernel (`Qwen4ExpParallelQSA`'s values kernel) walks its
///   33 key tiles with the next tile's value rows and scores loaded while the
///   current tile's softmax and MMA run, the value tile double-buffered (one
///   barrier per tile instead of three), and every tile's slot positions
///   computed once up front. Each output column still sees the same scores,
///   the same scale, mask, online max / exp2 / sum, rescale and MMA sequence
///   over the same key tiles in the same order, so the same bits.
///
/// Only the partitioned layout with one value chunk per partition (`DC *
/// OPARTS == 256`, the default 32 partitions) takes the pipelined kernel.
/// `DARKBLOOM_QWEN4_QSA_DECODE_CORE=0` (also `false/no/off`, read once)
/// keeps the uint32 cast and the original values kernel.
enum Qwen4ExpDecodePV {
    static let environmentKey = "DARKBLOOM_QWEN4_QSA_DECODE_CORE"

    /// `environmentKey` as this process started with it.
    static let enabledInProcess: Bool = enabled(environment: Qwen4ExpEnvironment.snapshot)

    static func enabled(environment: [String: String]) -> Bool {
        let raw = environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    /// Whether a target of `modelType` takes the pipelined decode core.
    static func applies(modelType: String, enabled: Bool = enabledInProcess) -> Bool {
        enabled && modelType.hasPrefix("qwen4_moe")
    }

    /// Whether a compact window takes the pipelined core (`enabled`: the
    /// model's `applies` / `qkApplies`): one request's calls only (a decode
    /// token or that request's MTP verify window). A batched decode's rows
    /// (`batchedRow`) keep the earlier kernels: sd2 BATCH selgate2 at 4.4K
    /// read c8 -2.0% plain / -1.7% MTP with them, c5 neutral. Same bits
    /// either way.
    static func coreApplies(_ enabled: Bool, batchedRow: Bool) -> Bool {
        enabled && !batchedRow
    }

    /// Whether the pipelined values kernel serves this layout.
    static func covers(valueTile: Int, partitions: Int, compactKV: Bool) -> Bool {
        compactKV && valueTile % 8 == 0 && valueTile * partitions == 256
    }

    /// `DARKBLOOM_QWEN4_QSA_DECODE_QK`: the QK score kernel of the same
    /// windows, software-pipelined (`scoresSource`). Read once.
    static let qkEnvironmentKey = "DARKBLOOM_QWEN4_QSA_DECODE_QK"
    static let qkEnabledInProcess: Bool = qkEnabled(environment: Qwen4ExpEnvironment.snapshot)

    static func qkEnabled(environment: [String: String]) -> Bool {
        let raw = environment[qkEnvironmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    static func qkApplies(modelType: String, enabled: Bool = qkEnabledInProcess) -> Bool {
        enabled && modelType.hasPrefix("qwen4_moe")
    }

    /// `DARKBLOOM_QWEN4_QSA_PV_TUNE=1`: enables load-time QK/PV tile & partition tuning
    /// (default off: 40-core M5 Max measurements in `c4994b68` showed +0.6–1.4% faster
    /// copied-text decode with PV tuning disabled).
    static let tuneEnvironmentKey = "DARKBLOOM_QWEN4_QSA_PV_TUNE"
    static let tuneEnabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[tuneEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return ["1", "true", "yes", "on"].contains(raw ?? "")
    }()

    struct TunedConfig: Sendable {
        let scoresDimChunk: Int
        let valuePartitions: Int
        let useTilePosValues: Bool
    }

    /// `DARKBLOOM_QWEN4_QSA_WM1=0` keeps `WM=2, H_PAD=16` on GQA=8 QSA decode/verify.
    /// When enabled, GQA=8 drops the empty second SIMD group (`H_PAD=8, WM=1`,
    /// halving `score_bank` traffic and freeing 50% register/SIMD slots) while
    /// preserving `OPARTS=32`, verified bit-exact and raced per `qL`.
    static let wm1EnvironmentKey = "DARKBLOOM_QWEN4_QSA_WM1"
    static let wm1EnabledInProcess: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[wm1EnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()

    struct CompactPlan: Sendable {
        let wm: Int
        let scoresDimChunk: Int
        let useTilePosValues: Bool
    }

    private struct KernelKey: Hashable {
        let gqa: Int
        let wm: Int
    }

    private struct TuneKey: Hashable {
        let gqa: Int
        let queryTokens: Int
    }

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [KernelKey: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var tilePosKernels: [KernelKey: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var scoreKernels: [KernelKey: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var tunedConfigs: [TuneKey: TunedConfig] = [:]
    nonisolated(unsafe) private static var wm1Plans: [Int: CompactPlan] = [:]
    nonisolated(unsafe) private static var wm1PreChecked = false

    static func tunedConfig(gqa: Int, queryTokens: Int) -> TunedConfig? {
        guard tuneEnabledInProcess else { return nil }
        return kernelLock.withLock {
            tunedConfigs[TuneKey(gqa: gqa, queryTokens: queryTokens)]
        }
    }

    static func valuesTilePosKernel(gqa: Int, wm: Int = 2) -> MLXFast.MLXFastKernel {
        let key = KernelKey(gqa: gqa, wm: wm)
        return kernelLock.withLock {
            if let cached = tilePosKernels[key] { return cached }
            let suffix = wm == 2 ? "" : "_wm\(wm)"
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ordered_pv_pipelined_tilepos_gqa\(gqa)\(suffix)",
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"],
                source: valuesTilePosSource(gqa: gqa, wm: wm),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            tilePosKernels[key] = kernel
            return kernel
        }
    }

    /// Compact GQA=8 QSA attend using `WM=1, H_PAD=8` when verified & won at load.
    static func attendCompact(
        inputs: [MLXArray], queryTokens: Int, dtype: DType, outputShape: [Int], gqa: Int
    ) -> MLXArray? {
        guard wm1EnabledInProcess, gqa == 8, dtype == .bfloat16 else { return nil }
        let plan = kernelLock.withLock { wm1Plans[queryTokens] }
        guard let plan, plan.wm == 1 else { return nil }
        let keyTiles = (Qwen4ExpCompactQSA.slotsPerQuery + 63) / 64
        let simdWidth = 32
        let kvHeads = 2
        let partitions = 32
        let valueTile = 8
        let bank = scoresKernel(gqa: gqa, wm: 1)(
            [inputs[0], inputs[1], inputs[3], inputs[4]],
            template: [("T", dtype), ("BK", 64), ("DC", plan.scoresDimChunk)],
            grid: (queryTokens * simdWidth, kvHeads, keyTiles),
            threadGroup: (simdWidth, 1, 1),
            outputShapes: [[queryTokens, kvHeads, 8, keyTiles * 64]],
            outputDTypes: [.float32])[0]
        let pvKernel = plan.useTilePosValues
            ? valuesTilePosKernel(gqa: gqa, wm: 1)
            : valuesKernel(gqa: gqa, wm: 1)
        return pvKernel(
            [inputs[0], inputs[2], inputs[3], inputs[4], bank],
            template: [("T", dtype), ("BK", 64), ("DC", valueTile), ("OPARTS", partitions)],
            grid: (queryTokens * simdWidth, kvHeads, partitions),
            threadGroup: (simdWidth, 1, 1),
            outputShapes: [outputShape], outputDTypes: [dtype])[0]
    }

    /// Load-time uint16 exact verification and per-width race for GQA=8 `WM=1, H_PAD=8`
    /// (`score_bank` halved to 8 rows, 0 wasted SIMD group), keeping `OPARTS=32` intact.
    static func preCheckWM1(dtype: DType) {
        guard wm1EnabledInProcess, Device.defaultDevice().deviceType == .gpu, dtype == .bfloat16
        else { return }
        let shouldRun = kernelLock.withLock { () -> Bool in
            if wm1PreChecked { return false }
            wm1PreChecked = true
            return true
        }
        guard shouldRun else { return }

        let gqa = 8
        let heads = gqa * 2
        let kL = 4096
        let slotsPerQuery = Qwen4ExpCompactQSA.slotsPerQuery
        let keyTiles = (slotsPerQuery + 63) / 64
        let baseScores = scoresKernel(gqa: gqa, wm: 2)
        let baseValues = valuesKernel(gqa: gqa, wm: 2)
        let wm1Scores = scoresKernel(gqa: gqa, wm: 1)
        let wm1Values = valuesKernel(gqa: gqa, wm: 1)
        let wm1ValuesTP = valuesTilePosKernel(gqa: gqa, wm: 1)

        for qL in 1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens {
            let offset = MLXArray([Int32(kL - qL), Int32(kL)])
            var probes: [(q: MLXArray, k: MLXArray, v: MLXArray, sel: MLXArray)] = []
            for p in 0 ..< 3 {
                let seed = UInt64(0x5157_4D00 + qL * 16 + p)
                let q = (MLXRandom.normal([1, heads, qL, 256], key: MLXRandom.key(seed))
                    * Float(0.3)).asType(dtype)
                let k = (MLXRandom.normal([1, 2, qL * slotsPerQuery, 256], key: MLXRandom.key(seed + 1))
                    * Float(0.3)).asType(dtype)
                let v = (MLXRandom.normal([1, 2, qL * slotsPerQuery, 256], key: MLXRandom.key(seed + 2))
                    * Float(0.3)).asType(dtype)
                let sel = MLXRandom.randInt(
                    0 ..< (kL / 4), [1, 1, qL, 512], key: MLXRandom.key(seed + 3)
                ).asType(.int32)
                probes.append((q, k, v, sel))
            }

            func runPair(
                _ p: (q: MLXArray, k: MLXArray, v: MLXArray, sel: MLXArray),
                wm: Int, dc: Int, tilePos: Bool
            ) -> MLXArray {
                let sk = wm == 1 ? wm1Scores : baseScores
                let vk = wm == 1 ? (tilePos ? wm1ValuesTP : wm1Values) : baseValues
                let bank = sk(
                    [p.q, p.k, p.sel, offset],
                    template: [("T", dtype), ("BK", 64), ("DC", dc)],
                    grid: (qL * 32, 2 * wm, keyTiles), threadGroup: (32, wm, 1),
                    outputShapes: [[qL, 2, 8 * wm, keyTiles * 64]], outputDTypes: [.float32])[0]
                return vk(
                    [p.q, p.v, p.sel, offset, bank],
                    template: [("T", dtype), ("BK", 64), ("DC", 8), ("OPARTS", 32)],
                    grid: (qL * 32, 2 * wm, 32), threadGroup: (32, wm, 1),
                    outputShapes: [[1, heads, qL, 256]], outputDTypes: [dtype])[0]
            }

            let chosen: CompactPlan? = try? withError { fault -> CompactPlan? in
                // 1. Verify (wm=1, dc=64, tp=false) bit-exact against baseline (wm=2, dc=64, tp=false).
                for p in probes {
                    let ref = runPair(p, wm: 2, dc: 64, tilePos: false)
                    let cand = runPair(p, wm: 1, dc: 64, tilePos: false)
                    let same = all(ref.view(dtype: .uint16) .== cand.view(dtype: .uint16))
                    try fault.check()
                    try checkedEval(same)
                    guard same.item(Bool.self) else { return nil }
                }
                let wm1Wins = try Qwen4ExpKernelChoice.preferAlternative(
                    "qsa decode wm1 gqa8 qL=\(qL)", outputs: 1
                ) { alt, i in
                    [runPair(probes[i % probes.count], wm: alt ? 1 : 2, dc: 64, tilePos: false)]
                }
                try fault.check()
                guard wm1Wins else { return nil }

                // 2. Race scores DC=32 (11.5 KB < 16 KB) vs DC=64 inside WM=1.
                var bestDC = 64
                var dc32Ok = true
                for p in probes where dc32Ok {
                    let ref = runPair(p, wm: 2, dc: 64, tilePos: false)
                    let cand = runPair(p, wm: 1, dc: 32, tilePos: false)
                    let same = all(ref.view(dtype: .uint16) .== cand.view(dtype: .uint16))
                    try fault.check()
                    try checkedEval(same)
                    if !same.item(Bool.self) { dc32Ok = false }
                }
                if dc32Ok {
                    let dc32Wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "qsa decode wm1 dc=32 gqa8 qL=\(qL)", outputs: 1
                    ) { alt, i in
                        let p = probes[i % probes.count]
                        return [wm1Scores(
                            [p.q, p.k, p.sel, offset],
                            template: [("T", dtype), ("BK", 64), ("DC", alt ? 32 : 64)],
                            grid: (qL * 32, 2, keyTiles), threadGroup: (32, 1, 1),
                            outputShapes: [[qL, 2, 8, keyTiles * 64]], outputDTypes: [.float32])[0]]
                    }
                    try fault.check()
                    if dc32Wins { bestDC = 32 }
                }

                // 3. Race values tilePos (4.5 KB < 16 KB) vs base (12.5 KB) inside WM=1 at OPARTS=32.
                var useTilePos = false
                var tpOk = true
                for p in probes where tpOk {
                    let ref = runPair(p, wm: 2, dc: 64, tilePos: false)
                    let cand = runPair(p, wm: 1, dc: bestDC, tilePos: true)
                    let same = all(ref.view(dtype: .uint16) .== cand.view(dtype: .uint16))
                    try fault.check()
                    try checkedEval(same)
                    if !same.item(Bool.self) { tpOk = false }
                }
                if tpOk {
                    let baseBanks = probes.map { p in
                        wm1Scores(
                            [p.q, p.k, p.sel, offset],
                            template: [("T", dtype), ("BK", 64), ("DC", bestDC)],
                            grid: (qL * 32, 2, keyTiles), threadGroup: (32, 1, 1),
                            outputShapes: [[qL, 2, 8, keyTiles * 64]], outputDTypes: [.float32])[0]
                    }
                    try checkedEval(baseBanks)
                    let tpWins = try Qwen4ExpKernelChoice.preferAlternative(
                        "qsa decode wm1 tilepos gqa8 qL=\(qL)", outputs: 1
                    ) { alt, i in
                        let idx = i % probes.count
                        let p = probes[idx]
                        let vk = alt ? wm1ValuesTP : wm1Values
                        return [vk(
                            [p.q, p.v, p.sel, offset, baseBanks[idx]],
                            template: [("T", dtype), ("BK", 64), ("DC", 8), ("OPARTS", 32)],
                            grid: (qL * 32, 2, 32), threadGroup: (32, 1, 1),
                            outputShapes: [[1, heads, qL, 256]], outputDTypes: [dtype])[0]]
                    }
                    try fault.check()
                    if tpWins { useTilePos = true }
                }

                return CompactPlan(wm: 1, scoresDimChunk: bestDC, useTilePosValues: useTilePos)
            }
            if let chosen {
                kernelLock.withLock { wm1Plans[qL] = chosen }
            }
        }
    }

    /// Load-time uint16 bit-exact verification and per-width race for QSA
    /// decode/verify QK (`DC = 32` <= 12.8 KB vs `DC = 64` 22.8 KB) and PV
    /// (`OPARTS in [8, 16, 32]` with double-buffered per-tile `selected_pos`
    /// <= 10.5 KB vs baseline 32-partition `valuesKernel`).
    static func preCheck(gqa: Int, dtype: DType) {
        guard tuneEnabledInProcess, Device.defaultDevice().deviceType == .gpu,
            dtype == .bfloat16, qwen4SparseGQAGroups.contains(gqa)
        else { return }
        let alreadyChecked = kernelLock.withLock {
            tunedConfigs[TuneKey(gqa: gqa, queryTokens: 1)] != nil
        }
        guard !alreadyChecked else { return }

        let heads = gqa * 2
        let kL = 4096
        let slotsPerQuery = Qwen4ExpCompactQSA.slotsPerQuery
        let keyTiles = (slotsPerQuery + 63) / 64
        let scoresKernelRef = scoresKernel(gqa: gqa)
        let baseValuesKernel = valuesKernel(gqa: gqa)
        let tilePosValues = valuesTilePosKernel(gqa: gqa)

        for qL in 1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens {
            let offset = MLXArray([Int32(kL - qL), Int32(kL)])
            var probes: [(q: MLXArray, k: MLXArray, v: MLXArray, sel: MLXArray)] = []
            for p in 0 ..< 3 {
                let seed = UInt64(0x5153_4100 + qL * 16 + p)
                let q = (MLXRandom.normal([1, heads, qL, 256], key: MLXRandom.key(seed))
                    * Float(0.3)).asType(dtype)
                let k = (MLXRandom.normal([1, 2, qL * slotsPerQuery, 256], key: MLXRandom.key(seed + 1))
                    * Float(0.3)).asType(dtype)
                let v = (MLXRandom.normal([1, 2, qL * slotsPerQuery, 256], key: MLXRandom.key(seed + 2))
                    * Float(0.3)).asType(dtype)
                let maxBlocks = kL / 4
                let sel = MLXRandom.randInt(
                    0 ..< maxBlocks, [1, 1, qL, 512], key: MLXRandom.key(seed + 3)
                ).asType(.int32)
                probes.append((q, k, v, sel))
            }

            func runScores(_ p: (q: MLXArray, k: MLXArray, v: MLXArray, sel: MLXArray), dc: Int)
                -> MLXArray
            {
                scoresKernelRef(
                    [p.q, p.k, p.sel, offset],
                    template: [("T", dtype), ("BK", 64), ("DC", dc)],
                    grid: (qL * 32, 2 * 2, keyTiles), threadGroup: (32, 2, 1),
                    outputShapes: [[qL, 2, 16, keyTiles * 64]], outputDTypes: [.float32])[0]
            }

            func runValues(
                _ p: (q: MLXArray, k: MLXArray, v: MLXArray, sel: MLXArray),
                bank: MLXArray, partitions: Int, tilePos: Bool
            ) -> MLXArray {
                let kernel = tilePos ? tilePosValues : baseValuesKernel
                return kernel(
                    [p.q, p.v, p.sel, offset, bank],
                    template: [("T", dtype), ("BK", 64), ("DC", 256 / partitions), ("OPARTS", partitions)],
                    grid: (qL * 32, 2 * 2, partitions), threadGroup: (32, 2, 1),
                    outputShapes: [[1, heads, qL, 256]], outputDTypes: [dtype])[0]
            }

            let chosen: TunedConfig? = try? withError { fault -> TunedConfig? in
                // 1. Verify QK DC=32 bit-exact vs DC=64, then race per qL.
                var dc32Ok = true
                for p in probes {
                    let refS = runScores(p, dc: 64)
                    let candS = runScores(p, dc: 32)
                    let same = all(refS.view(dtype: .uint32) .== candS.view(dtype: .uint32))
                    try fault.check()
                    try checkedEval(same)
                    if !same.item(Bool.self) {
                        dc32Ok = false
                        break
                    }
                }
                var bestDC = 64
                if dc32Ok {
                    let wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "qsa decode qk dc=32 vs dc=64 qL=\(qL)", outputs: 1
                    ) { alt, i in
                        [runScores(probes[i], dc: alt ? 32 : 64)]
                    }
                    try fault.check()
                    if wins { bestDC = 32 }
                }

                // 2. Verify tilePos values kernel across OPARTS = 32, 16, 8 bit-exact vs baseline 32.
                let baseBanks = probes.map { runScores($0, dc: bestDC) }
                try checkedEval(baseBanks)
                var validOparts: [Int] = []
                for op in [32, 16, 8] {
                    var opOk = true
                    for (idx, p) in probes.enumerated() {
                        let refV = runValues(p, bank: baseBanks[idx], partitions: 32, tilePos: false)
                        let candV = runValues(p, bank: baseBanks[idx], partitions: op, tilePos: true)
                        let same = all(refV.view(dtype: .uint16) .== candV.view(dtype: .uint16))
                        try fault.check()
                        try checkedEval(same)
                        if !same.item(Bool.self) {
                            opOk = false
                            break
                        }
                    }
                    if opOk { validOparts.append(op) }
                }

                var bestOparts = 32
                var useTilePos = false
                if validOparts.contains(32) {
                    let tilePos32Wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "qsa decode pv tilepos oparts=32 qL=\(qL)", outputs: 1
                    ) { alt, i in
                        [runValues(probes[i], bank: baseBanks[i], partitions: 32, tilePos: alt)]
                    }
                    try fault.check()
                    if tilePos32Wins { useTilePos = true }
                }
                for op in validOparts where op != 32 {
                    let curOparts = bestOparts
                    let curTilePos = useTilePos
                    let wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "qsa decode pv oparts=\(op) qL=\(qL)", outputs: 1
                    ) { alt, i in
                        if alt {
                            return [runValues(probes[i], bank: baseBanks[i], partitions: op, tilePos: true)]
                        }
                        return [runValues(
                            probes[i], bank: baseBanks[i], partitions: curOparts, tilePos: curTilePos)]
                    }
                    try fault.check()
                    if wins {
                        bestOparts = op
                        useTilePos = true
                    }
                }
                return TunedConfig(
                    scoresDimChunk: bestDC, valuePartitions: bestOparts, useTilePosValues: useTilePos)
            }
            if let chosen {
                kernelLock.withLock {
                    tunedConfigs[TuneKey(gqa: gqa, queryTokens: qL)] = chosen
                }
            }
        }
        let summary = (1 ... Qwen4ExpGatheredQSA.optimizedVerifyMaxQueryTokens).map { qL in
            let cfg = tunedConfig(gqa: gqa, queryTokens: qL)
            return "qL=\(qL):(qkDC=\(cfg?.scoresDimChunk ?? 64),op=\(cfg?.valuePartitions ?? 32),tp=\(cfg?.useTilePosValues ?? false))"
        }.joined(separator: " ")
        FileHandle.standardError.write(Data("[qwen4-qsa-pv-tune] gqa=\(gqa) \(summary)\n".utf8))
    }

    static func scoresKernel(gqa: Int, wm: Int = 2) -> MLXFast.MLXFastKernel {
        let key = KernelKey(gqa: gqa, wm: wm)
        return kernelLock.withLock {
            if let cached = scoreKernels[key] { return cached }
            let suffix = wm == 2 ? "" : "_wm\(wm)"
            let kernel = MLXFast.metalKernel(
                name: "qwen4_parallel_qk_scores_pipelined_gqa\(gqa)\(suffix)",
                inputNames: ["queries", "keys", "selected", "q_offset"],
                outputNames: ["output"],
                source: scoresSource(gqa: gqa, wm: wm),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            scoreKernels[key] = kernel
            return kernel
        }
    }

    /// `Qwen4ExpParallelQSA.scoresSource(gqa:)` (the QK-only Steel prefix +
    /// dot + score store) for COMPACT_KV and !STRIDED_KV, software-pipelined:
    /// each 64-wide dimension chunk's query and key words are loaded while
    /// the previous chunk's MMA runs, into double-buffered tiles (one barrier
    /// per chunk instead of two). Keys are staged key-major (one 16-byte
    /// store per lane, as the prefill key-major kernel does); every fragment
    /// register receives the same element, so each score is the same MMA
    /// chain over the same chunks in the same order.
    static func scoresSource(gqa: Int, wm: Int = 2) -> String {
        precondition(wm == 1 || wm == 2)
        let hPad = 8 * wm
        return """
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(q_offset[1]);
            constexpr int kCompressRatio = 4;
            constexpr int kTail = 3;
            constexpr int kTopk = 512;
            constexpr int selected_tokens = kTopk * kCompressRatio + kTail;
            constexpr int n_tiles = (selected_tokens + BK - 1) / BK;
            if (tid.x >= qL || tid.y >= 2u || tid.z >= uint(n_tiles)) {
                return;
            }

            constexpr int GQA = \(gqa);
            constexpr int H_PAD = \(hPad);
            constexpr int D = 256;
            constexpr int WM = \(wm);
            constexpr short kFragSize = 8;
            constexpr short pad = 16 / sizeof(T);
            constexpr short LDQ = DC + pad;
            constexpr short LDV = DC + pad;
            constexpr int TQ = 1;
            constexpr int TK = BK / kFragSize;
            constexpr int TDC = DC / kFragSize;
            constexpr int D_CHUNKS = D / DC;
            constexpr int tgp_size = WM * 32;
            constexpr int Q_ELEMS = H_PAD * (DC / 8);
            constexpr int QPT = (Q_ELEMS + tgp_size - 1) / tgp_size;
            constexpr int K_ELEMS = BK * (DC / 8);
            constexpr int KPT = (K_ELEMS + tgp_size - 1) / tgp_size;

            const int lane = int(simd_group_id * 32 + simd_lane_id);
            const int q_pos = int(tid.x);
            const int kv_head = int(tid.y);

            threadgroup T Qs[2][H_PAD * LDQ];
            threadgroup T Ks[2][BK * LDV];
            threadgroup int selected_pos[BK];

            using Frag = QsaBaseMMAFrag<float>;
            QsaMMATile<float, TQ, 1> Qtile;
            QsaMMATile<float, 1, TK> Ktile;
            QsaMMATile<float, TQ, TK> Stile;

            const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
            const short sm = simd_coord.y;
            const short sn = simd_coord.x;
            const short tm = kFragSize * TQ * short(simd_group_id);
            const short Qs_offset = (tm + sm) * LDQ + sn;

            const int query_head_base = kv_head * GQA;
            const device T* q_base = queries
                + size_t(query_head_base) * size_t(queries_strides[1])
                + size_t(q_pos) * size_t(queries_strides[2]);
            const device T* k_base = keys + int64_t(kv_head) * keys_strides[1];
            const size_t topk_row = size_t(q_pos) * size_t(selected_strides[2]);
            const int q_abs = int(q_offset[0]) + q_pos;
            const int complete_blocks = (q_abs + 1) / kCompressRatio;
            const int valid_blocks = complete_blocks < kTopk ? complete_blocks : kTopk;
            const int ktile = int(tid.z);
            const int topk_off = ktile * BK;

            for (int k = lane; k < BK; k += tgp_size) {
                const int slot = topk_off + k;
                int k_pos = -1;
                if (slot < kTopk * kCompressRatio) {
                    const int block_slot = slot / kCompressRatio;
                    if (block_slot < valid_blocks) {
                        const uint raw_block = uint(selected[topk_row + size_t(block_slot)]);
                        const ulong candidate = ulong(raw_block) * 4ul
                            + ulong(slot % kCompressRatio);
                        if (candidate < ulong(kL) && candidate <= ulong(q_abs)) {
                            k_pos = int(candidate);
                        }
                    }
                } else if (slot < selected_tokens) {
                    const int candidate = complete_blocks * 4
                        + (slot - kTopk * kCompressRatio);
                    if (candidate < int(kL) && candidate <= q_abs) {
                        k_pos = candidate;
                    }
                }
                selected_pos[k] = k_pos;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint4 qw[QPT];
            uint4 kw[KPT];
            Stile.clear();
            for (int dchunk = -1; dchunk < D_CHUNKS; ++dchunk) {
                const int buf = dchunk & 1;
                if (dchunk >= 0) {
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < QPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < Q_ELEMS) {
                            const int h = elem / (DC / 8);
                            const int d8 = elem - h * (DC / 8);
                            *((threadgroup uint4*)(Qs[buf] + h * LDQ) + d8) = qw[i];
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < KPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < K_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            *((threadgroup uint4*)(Ks[buf] + k * LDV) + d8) = kw[i];
                        }
                    }
                }
                if (dchunk + 1 < D_CHUNKS) {
                    const int nbase = (dchunk + 1) * DC;
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < QPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        uint4 word = uint4(0);
                        if (elem < Q_ELEMS) {
                            const int h = elem / (DC / 8);
                            const int d8 = elem - h * (DC / 8);
                            if (h < GQA) {
                                word = *((const device uint4*)(q_base
                                    + size_t(h) * size_t(queries_strides[1])
                                    + nbase) + d8);
                            }
                        }
                        qw[i] = word;
                    }
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < KPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        uint4 word = uint4(0);
                        if (elem < K_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            if (selected_pos[k] >= 0) {
                                const size_t physical_row =
                                    size_t(q_pos) * size_t(selected_tokens) + size_t(topk_off + k);
                                word = *((const device uint4*)(k_base
                                    + physical_row * size_t(keys_strides[2])
                                    + nbase) + d8);
                            }
                        }
                        kw[i] = word;
                    }
                }
                if (dchunk < 0) {
                    continue;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                STEEL_PRAGMA_UNROLL
                for (short dd = 0; dd < TDC; ++dd) {
                    simdgroup_barrier(mem_flags::mem_none);
                    Qtile.template load<T, 1, 1, LDQ, 1>(&Qs[buf][Qs_offset + dd * kFragSize]);
                    Ktile.template load<T, 1, 1, 1, LDV>(&Ks[buf][sn * LDV + sm + dd * kFragSize]);
                    simdgroup_barrier(mem_flags::mem_none);
                    qsa_tile_matmad<float, TQ, TK, 1>(Stile, Qtile, Ktile, Stile);
                }
            }

            const int padded_tokens = n_tiles * BK;
            device float* dst = output
                + ((size_t(q_pos) * 2 + size_t(kv_head)) * H_PAD + size_t(tm + sm))
                    * size_t(padded_tokens)
                + size_t(topk_off + sn);
            Stile.template store_safe<float, 1, 1>(
                dst, padded_tokens, short2(BK - sn, H_PAD - (tm + sm)));
        """
    }

    static func valuesKernel(gqa: Int, wm: Int = 2) -> MLXFast.MLXFastKernel {
        let key = KernelKey(gqa: gqa, wm: wm)
        return kernelLock.withLock {
            if let cached = kernels[key] { return cached }
            let suffix = wm == 2 ? "" : "_wm\(wm)"
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ordered_pv_pipelined_gqa\(gqa)\(suffix)",
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"],
                source: valuesSource(gqa: gqa, wm: wm),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            kernels[key] = kernel
            return kernel
        }
    }

    /// `qwen4SparseGQASteelPrefix(gqa:) + scoreLoad +
    /// qwen4SparseGQASteelValueSource` for COMPACT_KV, !STRIDED_KV and
    /// O_CHUNKS == 1, software-pipelined.
    static func valuesSource(gqa: Int, wm: Int = 2) -> String {
        precondition(wm == 1 || wm == 2)
        let hPad = 8 * wm
        return """
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(q_offset[1]);
            if (tid.x >= qL || tid.y >= 2u || tid.z >= uint(OPARTS)) {
                return;
            }

            constexpr int GQA = \(gqa);
            constexpr int H_PAD = \(hPad);
            constexpr int D = 256;
            constexpr int WM = \(wm);
            constexpr short kFragSize = 8;
            constexpr short pad = 16 / sizeof(T);
            constexpr short LDV = DC + pad;
            constexpr int TQ = 1;
            constexpr int TK = BK / kFragSize;
            constexpr int TDC = DC / kFragSize;
            constexpr int D_CHUNKS = D / DC;
            constexpr int O_CHUNKS = D_CHUNKS / OPARTS;
            static_assert(O_CHUNKS == 1, "pipelined PV covers one value chunk per partition");
            constexpr int tgp_size = WM * 32;
            constexpr int kCompressRatio = 4;
            constexpr int kTail = 3;
            constexpr int kTopk = 512;
            constexpr int selected_tokens = kTopk * kCompressRatio + kTail;
            constexpr int n_tiles = (selected_tokens + BK - 1) / BK;
            constexpr int padded_tokens = n_tiles * BK;
            constexpr int V_ELEMS = BK * (DC / 8);
            constexpr int VPT = (V_ELEMS + tgp_size - 1) / tgp_size;

            const int lane = int(simd_group_id * 32 + simd_lane_id);
            const int q_pos = int(tid.x);
            const int kv_head = int(tid.y);

            threadgroup int selected_pos[padded_tokens];
            threadgroup T KVs[2][BK * LDV];

            using Frag = QsaBaseMMAFrag<float>;
            QsaMMATile<float, TQ, TK> Stile;
            QsaMMATile<float, TQ, TK> Snext;
            QsaMMATile<float, 1, 1> Vtile;
            QsaMMATile<float, TQ, O_CHUNKS * TDC> Otile;
            Otile.clear();

            const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
            const short sm = simd_coord.y;
            const short sn = simd_coord.x;
            const short tm = kFragSize * TQ * short(simd_group_id);
            const short Vs_offset = sm * LDV + sn;

            const float scale = (1.0f / 16.0f) * M_LOG2E_F;
            float max_score[1];
            float sum_score[1] = {0};
            max_score[0] = Limits<float>::finite_min;

            const int query_head_base = kv_head * GQA;
            const device T* v_base = values + int64_t(kv_head) * values_strides[1];
            const size_t topk_row = size_t(q_pos) * size_t(selected_strides[2]);
            const int q_abs = int(q_offset[0]) + q_pos;
            const int complete_blocks = (q_abs + 1) / kCompressRatio;
            const int valid_blocks = complete_blocks < kTopk ? complete_blocks : kTopk;
            const int dbase = int(tid.z) * DC;
            const device float* score_row = score_bank
                + ((size_t(q_pos) * 2 + size_t(kv_head)) * H_PAD + size_t(tm + sm))
                    * size_t(padded_tokens)
                + size_t(sn);

            // Every tile's slot positions (the prefix's per-tile staging).
            for (int slot = lane; slot < padded_tokens; slot += tgp_size) {
                int k_pos = -1;
                if (slot < kTopk * kCompressRatio) {
                    const int block_slot = slot / kCompressRatio;
                    if (block_slot < valid_blocks) {
                        const uint raw_block = uint(selected[topk_row + size_t(block_slot)]);
                        const ulong candidate = ulong(raw_block) * 4ul
                            + ulong(slot % kCompressRatio);
                        if (candidate < ulong(kL) && candidate <= ulong(q_abs)) {
                            k_pos = int(candidate);
                        }
                    }
                } else if (slot < selected_tokens) {
                    const int candidate = complete_blocks * 4
                        + (slot - kTopk * kCompressRatio);
                    if (candidate < int(kL) && candidate <= q_abs) {
                        k_pos = candidate;
                    }
                }
                selected_pos[slot] = k_pos;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Iteration ktile stages tile ktile's value words (loaded one
            // iteration earlier) and scores, then loads tile ktile + 1 before
            // the barrier, so those loads overlap this tile's softmax and MMA.
            uint4 vnext[VPT];
            for (int ktile = -1; ktile < n_tiles; ++ktile) {
                const int buf = ktile & 1;
                const int topk_off = ktile * BK;
                if (ktile >= 0) {
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            *((threadgroup uint4*)(KVs[buf] + k * LDV) + d8) = vnext[i];
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < decltype(Stile)::kNumFrags; ++i) {
                        Stile.val_frags[i] = Snext.val_frags[i];
                    }
                }
                if (ktile + 1 < n_tiles) {
                    const int next_off = topk_off + BK;
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        uint4 word = uint4(0);
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            if (selected_pos[next_off + k] >= 0) {
                                const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                                    + size_t(next_off + k);
                                word = *((const device uint4*)(v_base
                                    + physical_row * size_t(values_strides[2])
                                    + dbase) + d8);
                            }
                        }
                        vnext[i] = word;
                    }
                    const device float* src = score_row + size_t(next_off);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; ++j) {
                        Frag::load(Snext.frag_at(0, j), src + j * kFragSize, padded_tokens, 1);
                    }
                }
                if (ktile < 0) {
                    continue;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {
                    Stile.elems()[i] *= scale;
                }
                {
                    constexpr float neg_inf = float(-INFINITY);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < decltype(Stile)::kTileCols; ++j) {
                        const short col_pos = sn + j * 8;
                        STEEL_PRAGMA_UNROLL
                        for (short e = 0; e < 2; ++e) {
                            if (selected_pos[topk_off + col_pos + e] < 0) {
                                Stile.frag_at(0, j)[e] = neg_inf;
                            }
                        }
                    }
                }

                float new_max[1];
                float factor[1];
                new_max[0] = max_score[0];
                Stile.template row_reduce<QsaMaxOp>(new_max);
                Stile.template row_bin_op<QsaExpSubOp>(new_max);
                factor[0] = metal::fast::exp2(max_score[0] - new_max[0]);
                max_score[0] = new_max[0];
                float sum_score_tmp[1] = {0};
                Stile.template row_reduce<QsaSumOp>(sum_score_tmp);
                sum_score[0] = sum_score[0] * factor[0] + sum_score_tmp[0];
                Otile.template row_bin_op<QsaMulOp>(factor);

                STEEL_PRAGMA_UNROLL
                for (short id = 0; id < TDC; ++id) {
                    STEEL_PRAGMA_UNROLL
                    for (short ik = 0; ik < TK; ++ik) {
                        const short kk = ik * kFragSize;
                        const short dd = id * kFragSize;
                        Vtile.template load<T, 1, 1, LDV, 1>(
                            &KVs[buf][Vs_offset + kk * LDV + dd]);
                        Frag::mma(
                            Otile.frag_at(0, id),
                            Stile.frag_at(0, ik),
                            Vtile.frag_at(0, 0),
                            Otile.frag_at(0, id));
                    }
                }
            }

            Otile.template row_bin_op<QsaDivOp>(sum_score);
            const int o_ld = int(qL) * D;
            device T* out = output
                + size_t(query_head_base + tm + sm) * size_t(o_ld)
                + size_t(q_pos) * size_t(D)
                + size_t(tid.z) * size_t(O_CHUNKS * DC)
                + size_t(sn);
            const short rows_left = short(GQA - (tm + sm));
            if (rows_left > 0) {
                Otile.template store_safe<T, 1, 1>(out, o_ld, short2(O_CHUNKS * DC - sn, rows_left));
            }
        """
    }

    /// Pipelined values kernel with double-buffered per-tile `selected_pos[2][BK]`
    /// (512 B instead of 8,448 B), allowing `OPARTS = 8` (`DC = 32`, 10.5 KB) and
    /// `OPARTS = 16` (`DC = 16`, 6.5 KB) under 16 KB threadgroup memory.
    static func valuesTilePosSource(gqa: Int, wm: Int = 2) -> String {
        precondition(wm == 1 || wm == 2)
        let hPad = 8 * wm
        return """
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(q_offset[1]);
            if (tid.x >= qL || tid.y >= 2u || tid.z >= uint(OPARTS)) {
                return;
            }

            constexpr int GQA = \(gqa);
            constexpr int H_PAD = \(hPad);
            constexpr int D = 256;
            constexpr int WM = \(wm);
            constexpr short kFragSize = 8;
            constexpr short pad = 16 / sizeof(T);
            constexpr short LDV = DC + pad;
            constexpr int TQ = 1;
            constexpr int TK = BK / kFragSize;
            constexpr int TDC = DC / kFragSize;
            constexpr int D_CHUNKS = D / DC;
            constexpr int O_CHUNKS = D_CHUNKS / OPARTS;
            static_assert(O_CHUNKS == 1, "pipelined PV covers one value chunk per partition");
            constexpr int tgp_size = WM * 32;
            constexpr int kCompressRatio = 4;
            constexpr int kTail = 3;
            constexpr int kTopk = 512;
            constexpr int selected_tokens = kTopk * kCompressRatio + kTail;
            constexpr int n_tiles = (selected_tokens + BK - 1) / BK;
            constexpr int padded_tokens = n_tiles * BK;
            constexpr int V_ELEMS = BK * (DC / 8);
            constexpr int VPT = (V_ELEMS + tgp_size - 1) / tgp_size;

            const int lane = int(simd_group_id * 32 + simd_lane_id);
            const int q_pos = int(tid.x);
            const int kv_head = int(tid.y);

            threadgroup int selected_pos[2][BK];
            threadgroup T KVs[2][BK * LDV];

            using Frag = QsaBaseMMAFrag<float>;
            QsaMMATile<float, TQ, TK> Stile;
            QsaMMATile<float, TQ, TK> Snext;
            QsaMMATile<float, 1, 1> Vtile;
            QsaMMATile<float, TQ, O_CHUNKS * TDC> Otile;
            Otile.clear();

            const short2 simd_coord = Frag::get_coord(ushort(simd_lane_id));
            const short sm = simd_coord.y;
            const short sn = simd_coord.x;
            const short tm = kFragSize * TQ * short(simd_group_id);
            const short Vs_offset = sm * LDV + sn;

            const float scale = (1.0f / 16.0f) * M_LOG2E_F;
            float max_score[1];
            float sum_score[1] = {0};
            max_score[0] = Limits<float>::finite_min;

            const int query_head_base = kv_head * GQA;
            const device T* v_base = values + int64_t(kv_head) * values_strides[1];
            const size_t topk_row = size_t(q_pos) * size_t(selected_strides[2]);
            const int q_abs = int(q_offset[0]) + q_pos;
            const int complete_blocks = (q_abs + 1) / kCompressRatio;
            const int valid_blocks = complete_blocks < kTopk ? complete_blocks : kTopk;
            const int dbase = int(tid.z) * DC;
            const device float* score_row = score_bank
                + ((size_t(q_pos) * 2 + size_t(kv_head)) * H_PAD + size_t(tm + sm))
                    * size_t(padded_tokens)
                + size_t(sn);

            uint4 vnext[VPT];
            for (int ktile = -1; ktile < n_tiles; ++ktile) {
                const int buf = ktile & 1;
                const int next_buf = (ktile + 1) & 1;
                const int topk_off = ktile * BK;
                if (ktile >= 0) {
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            *((threadgroup uint4*)(KVs[buf] + k * LDV) + d8) = vnext[i];
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < decltype(Stile)::kNumFrags; ++i) {
                        Stile.val_frags[i] = Snext.val_frags[i];
                    }
                }
                if (ktile + 1 < n_tiles) {
                    for (int k = lane; k < BK; k += tgp_size) {
                        const int slot = topk_off + BK + k;
                        int k_pos = -1;
                        if (slot < kTopk * kCompressRatio) {
                            const int block_slot = slot / kCompressRatio;
                            if (block_slot < valid_blocks) {
                                const uint raw_block = uint(selected[topk_row + size_t(block_slot)]);
                                const ulong candidate = ulong(raw_block) * 4ul
                                    + ulong(slot % kCompressRatio);
                                if (candidate < ulong(kL) && candidate <= ulong(q_abs)) {
                                    k_pos = int(candidate);
                                }
                            }
                        } else if (slot < selected_tokens) {
                            const int candidate = complete_blocks * 4
                                + (slot - kTopk * kCompressRatio);
                            if (candidate < int(kL) && candidate <= q_abs) {
                                k_pos = candidate;
                            }
                        }
                        selected_pos[next_buf][k] = k_pos;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ktile + 1 < n_tiles) {
                    const int next_off = topk_off + BK;
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        uint4 word = uint4(0);
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            if (selected_pos[next_buf][k] >= 0) {
                                const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                                    + size_t(next_off + k);
                                word = *((const device uint4*)(v_base
                                    + physical_row * size_t(values_strides[2])
                                    + dbase) + d8);
                            }
                        }
                        vnext[i] = word;
                    }
                    const device float* src = score_row + size_t(next_off);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; ++j) {
                        Frag::load(Snext.frag_at(0, j), src + j * kFragSize, padded_tokens, 1);
                    }
                }
                if (ktile < 0) {
                    continue;
                }

                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < decltype(Stile)::kElemsPerTile; ++i) {
                    Stile.elems()[i] *= scale;
                }
                {
                    constexpr float neg_inf = float(-INFINITY);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < decltype(Stile)::kTileCols; ++j) {
                        const short col_pos = sn + j * 8;
                        STEEL_PRAGMA_UNROLL
                        for (short e = 0; e < 2; ++e) {
                            if (selected_pos[buf][col_pos + e] < 0) {
                                Stile.frag_at(0, j)[e] = neg_inf;
                            }
                        }
                    }
                }

                float new_max[1];
                float factor[1];
                new_max[0] = max_score[0];
                Stile.template row_reduce<QsaMaxOp>(new_max);
                Stile.template row_bin_op<QsaExpSubOp>(new_max);
                factor[0] = metal::fast::exp2(max_score[0] - new_max[0]);
                max_score[0] = new_max[0];
                float sum_score_tmp[1] = {0};
                Stile.template row_reduce<QsaSumOp>(sum_score_tmp);
                sum_score[0] = sum_score[0] * factor[0] + sum_score_tmp[0];
                Otile.template row_bin_op<QsaMulOp>(factor);

                STEEL_PRAGMA_UNROLL
                for (short id = 0; id < TDC; ++id) {
                    STEEL_PRAGMA_UNROLL
                    for (short ik = 0; ik < TK; ++ik) {
                        const short kk = ik * kFragSize;
                        const short dd = id * kFragSize;
                        Vtile.template load<T, 1, 1, LDV, 1>(
                            &KVs[buf][Vs_offset + kk * LDV + dd]);
                        Frag::mma(
                            Otile.frag_at(0, id),
                            Stile.frag_at(0, ik),
                            Vtile.frag_at(0, 0),
                            Otile.frag_at(0, id));
                    }
                }
            }

            Otile.template row_bin_op<QsaDivOp>(sum_score);
            const int o_ld = int(qL) * D;
            device T* out = output
                + size_t(query_head_base + tm + sm) * size_t(o_ld)
                + size_t(q_pos) * size_t(D)
                + size_t(tid.z) * size_t(O_CHUNKS * DC)
                + size_t(sn);
            const short rows_left = short(GQA - (tm + sm));
            if (rows_left > 0) {
                Otile.template store_safe<T, 1, 1>(out, o_ld, short2(O_CHUNKS * DC - sn, rows_left));
            }
        """
    }
}
