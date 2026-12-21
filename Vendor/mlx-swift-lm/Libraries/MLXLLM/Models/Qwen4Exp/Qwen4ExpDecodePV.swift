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

    /// `DARKBLOOM_QWEN4_QSA_PV_TUNE=1`: load-time QK/PV tile & partition tuning.
    /// Off by default: spariev measured copied text 0.5 to 1 % slower with it (c4994b68).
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

    private struct TuneKey: Hashable {
        let gqa: Int
        let queryTokens: Int
    }

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [Int: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var tilePosKernels: [Int: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var scoreKernels: [Int: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var tunedConfigs: [TuneKey: TunedConfig] = [:]

    static func tunedConfig(gqa: Int, queryTokens: Int) -> TunedConfig? {
        guard tuneEnabledInProcess else { return nil }
        return kernelLock.withLock {
            tunedConfigs[TuneKey(gqa: gqa, queryTokens: queryTokens)]
        }
    }

    static func valuesTilePosKernel(gqa: Int) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let cached = tilePosKernels[gqa] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ordered_pv_pipelined_tilepos_gqa\(gqa)",
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"],
                source: valuesTilePosSource(gqa: gqa),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            tilePosKernels[gqa] = kernel
            return kernel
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

    static func scoresKernel(gqa: Int) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let cached = scoreKernels[gqa] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_parallel_qk_scores_pipelined_gqa\(gqa)",
                inputNames: ["queries", "keys", "selected", "q_offset"],
                outputNames: ["output"],
                source: scoresSource(gqa: gqa),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            scoreKernels[gqa] = kernel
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
    static func scoresSource(gqa: Int) -> String {
        """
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
            constexpr int H_PAD = 16;
            constexpr int D = 256;
            constexpr int WM = 2;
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

            constexpr int QB = DC <= 32 ? 4 : 2;
            threadgroup T Qs[QB][H_PAD * LDQ];
            threadgroup T Ks[QB][BK * LDV];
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

            Stile.clear();
            if constexpr (DC <= 32) {
                // Four banks: two chunks staged per barrier (chunk & 3). The
                // pair barrier plus quad buffering preserves the original
                // per-chunk hazard window; chunk order and the MMA sequence
                // are unchanged, so every score bit is identical.
                uint4 qw[2 * QPT];
                uint4 kw[2 * KPT];
                                {
                    const int nbase = 0;
                    const int part = 0;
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
                        qw[part * QPT + i] = word;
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
                        kw[part * KPT + i] = word;
                    }
                }

                                {
                    const int nbase = DC;
                    const int part = 1;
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
                        qw[part * QPT + i] = word;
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
                        kw[part * KPT + i] = word;
                    }
                }

                for (int c0 = 0; c0 < D_CHUNKS; c0 += 2) {
                    for (int part = 0; part < 2; ++part) {
                        const int c = c0 + part;
                        if (c >= D_CHUNKS) {
                            break;
                        }
                                        {
                    const int c = c0 + part;
                    const int buf = c & 3;
                    
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < QPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < Q_ELEMS) {
                            const int h = elem / (DC / 8);
                            const int d8 = elem - h * (DC / 8);
                            *((threadgroup uint4*)(Qs[buf] + h * LDQ) + d8) = qw[part * QPT + i];
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < KPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < K_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            *((threadgroup uint4*)(Ks[buf] + k * LDV) + d8) = kw[part * KPT + i];
                        }
                    }
                }

                    }
                    for (int part = 0; part < 2; ++part) {
                        const int c = c0 + 2 + part;
                        if (c >= D_CHUNKS) {
                            break;
                        }
                                        {
                    const int nbase = (c0 + 2 + part) * DC;
                    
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
                        qw[part * QPT + i] = word;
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
                        kw[part * KPT + i] = word;
                    }
                }

                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int part = 0; part < 2; ++part) {
                        const int c = c0 + part;
                        if (c >= D_CHUNKS) {
                            break;
                        }
                                        {
                    const int buf = (c0 + part) & 3;
                    STEEL_PRAGMA_UNROLL
                    for (short dd = 0; dd < TDC; ++dd) {
                        simdgroup_barrier(mem_flags::mem_none);
                        Qtile.template load<T, 1, 1, LDQ, 1>(&Qs[buf][Qs_offset + dd * kFragSize]);
                        Ktile.template load<T, 1, 1, 1, LDV>(&Ks[buf][sn * LDV + sm + dd * kFragSize]);
                        simdgroup_barrier(mem_flags::mem_none);
                        qsa_tile_matmad<float, TQ, TK, 1>(Stile, Qtile, Ktile, Stile);
                    }
                }

                    }
                }
            } else {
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

    static func valuesKernel(gqa: Int) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let cached = kernels[gqa] { return cached }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ordered_pv_pipelined_gqa\(gqa)",
                inputNames: ["queries", "values", "selected", "q_offset", "score_bank"],
                outputNames: ["output"],
                source: valuesSource(gqa: gqa),
                header: qwen4SparseGQASteelHeader,
                ensureRowContiguous: true)
            kernels[gqa] = kernel
            return kernel
        }
    }

    /// `qwen4SparseGQASteelPrefix(gqa:) + scoreLoad +
    /// qwen4SparseGQASteelValueSource` for COMPACT_KV, !STRIDED_KV and
    /// O_CHUNKS == 1, software-pipelined.
    static func valuesSource(gqa: Int) -> String {
        """
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(q_offset[1]);
            if (tid.x >= qL || tid.y >= 2u || tid.z >= uint(OPARTS)) {
                return;
            }

            constexpr int GQA = \(gqa);
            constexpr int H_PAD = 16;
            constexpr int D = 256;
            constexpr int WM = 2;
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
            threadgroup T KVs[4][BK * LDV];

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

            // Pair-tile pipeline: each barrier publishes KVs for TWO compute
            // tiles (t0 = 2p, t1 = 2p+1), halving dynamic barrier count vs the
            // one-tile loop. Per-tile math order is unchanged (bit-exact):
            // scale -> neg_inf mask -> online-softmax rescale -> MMA.
            // KVs[tile & 3] quad-buffers; the next pair overwrites banks only
            // after the pair two iterations back has consumed them (the
            // intervening pair barrier orders all reads before those writes).

            uint4 vnextA[VPT];
            uint4 vnextB[VPT];
            // Prologue loads for tiles 0 and 1 (selected_pos is fully
            // published; no barrier needed before these global reads).
            {
                const int base0 = 0;
                STEEL_PRAGMA_UNROLL
                for (int i = 0; i < VPT; ++i) {
                    const int elem = lane + i * tgp_size;
                    uint4 wordA = uint4(0);
                    uint4 wordB = uint4(0);
                    if (elem < V_ELEMS) {
                        const int k = elem / (DC / 8);
                        const int d8 = elem - k * (DC / 8);
                        if (selected_pos[base0 + k] >= 0) {
                            const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                                + size_t(base0 + k);
                            wordA = *((const device uint4*)(v_base
                                + physical_row * size_t(values_strides[2])
                                + dbase) + d8);
                        }
                        if (selected_pos[base0 + BK + k] >= 0) {
                            const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                                + size_t(base0 + BK + k);
                            wordB = *((const device uint4*)(v_base
                                + physical_row * size_t(values_strides[2])
                                + dbase) + d8);
                        }
                    }
                    vnextA[i] = wordA;
                    vnextB[i] = wordB;
                }
                const device float* src = score_row;
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < TK; ++j) {
                    Frag::load(Snext.frag_at(0, j), src + j * kFragSize, padded_tokens, 1);
                }
            }

            for (int t0 = 0; t0 < n_tiles; t0 += 2) {
                const int t1 = t0 + 1;
                const bool has1 = t1 < n_tiles;
                const int buf0 = t0 & 3;
                const int buf1 = t1 & 3;
                const int t2 = t0 + 2;
                const int t3 = t1 + 2;

                // Stage this pair's KVs and score tile t0.
                STEEL_PRAGMA_UNROLL
                for (int i = 0; i < VPT; ++i) {
                    const int elem = lane + i * tgp_size;
                    if (elem < V_ELEMS) {
                        const int k = elem / (DC / 8);
                        const int d8 = elem - k * (DC / 8);
                        *((threadgroup uint4*)(KVs[buf0] + k * LDV) + d8) = vnextA[i];
                    }
                }
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < decltype(Stile)::kNumFrags; ++i) {
                    Stile.val_frags[i] = Snext.val_frags[i];
                }
                if (has1) {
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            *((threadgroup uint4*)(KVs[buf1] + k * LDV) + d8) = vnextB[i];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Prefetch the NEXT pair's value words first (largest loads),
                // then tile t1's scores (covered by tile t0's compute).
                if (t2 < n_tiles || t3 < n_tiles) {
                    const int base2 = t2 * BK;
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        uint4 wordA = uint4(0);
                        uint4 wordB = uint4(0);
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            if (t2 < n_tiles && selected_pos[base2 + k] >= 0) {
                                const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                                    + size_t(base2 + k);
                                wordA = *((const device uint4*)(v_base
                                    + physical_row * size_t(values_strides[2])
                                    + dbase) + d8);
                            }
                            if (t3 < n_tiles && selected_pos[base2 + BK + k] >= 0) {
                                const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                                    + size_t(base2 + BK + k);
                                wordB = *((const device uint4*)(v_base
                                    + physical_row * size_t(values_strides[2])
                                    + dbase) + d8);
                            }
                        }
                        vnextA[i] = wordA;
                        vnextB[i] = wordB;
                    }
                }
                if (has1) {
                    const device float* src1 = score_row + size_t(t1 * BK);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; ++j) {
                        Frag::load(Snext.frag_at(0, j), src1 + j * kFragSize, padded_tokens, 1);
                    }
                }

                // ---- compute tile t0 ----
                {
                    const int buf = buf0;
                    const int topk_off = t0 * BK;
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

                if (has1) {
                    // ---- compute tile t1 ----
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < decltype(Stile)::kNumFrags; ++i) {
                        Stile.val_frags[i] = Snext.val_frags[i];
                    }
                    const int buf = buf1;
                    const int topk_off = t1 * BK;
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

                // Score tile t2 for the next iteration (Snext is free again).
                if (t2 < n_tiles) {
                    const device float* src2 = score_row + size_t(t2 * BK);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; ++j) {
                        Frag::load(Snext.frag_at(0, j), src2 + j * kFragSize, padded_tokens, 1);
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
    static func valuesTilePosSource(gqa: Int) -> String {
        """
            uint simd_lane_id = thread_index_in_simdgroup;
            uint simd_group_id = simdgroup_index_in_threadgroup;
            uint3 tid = threadgroup_position_in_grid;
            uint qL = uint(queries_shape[2]);
            uint kL = uint(q_offset[1]);
            if (tid.x >= qL || tid.y >= 2u || tid.z >= uint(OPARTS)) {
                return;
            }

            constexpr int GQA = \(gqa);
            constexpr int H_PAD = 16;
            constexpr int D = 256;
            constexpr int WM = 2;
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

            threadgroup int selected_pos[4][BK];
            threadgroup T KVs[4][BK * LDV];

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

            // Pair-tile pipeline: one barrier publishes KVs + selected_pos for
            // TWO compute tiles; per-tile math order is unchanged (bit-exact).
            // Banks: selected_pos[tile & 3] (4-deep), KVs[tile & 3] (4-deep).
            // vnextA/vnextB hold the pair's two value-word sets; Snext carries
            // the pair's first tile scores, the second tile's scores are
            // re-loaded into Snext after the first compute covers the latency.

            // Prologue: token positions for tiles 0 and 1.
            for (int hh = 0; hh < 2; ++hh) {
                const int slot = hh * BK + lane;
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
                selected_pos[hh][lane] = k_pos;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint4 vnextA[VPT];
            uint4 vnextB[VPT];
            // Prologue loads for tiles 0 (vnextA + Snext) and 1 (vnextB).
            STEEL_PRAGMA_UNROLL
            for (int i = 0; i < VPT; ++i) {
                const int elem = lane + i * tgp_size;
                uint4 wordA = uint4(0);
                uint4 wordB = uint4(0);
                if (elem < V_ELEMS) {
                    const int k = elem / (DC / 8);
                    const int d8 = elem - k * (DC / 8);
                    if (selected_pos[0][k] >= 0) {
                        const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                            + size_t(k);
                        wordA = *((const device uint4*)(v_base
                            + physical_row * size_t(values_strides[2])
                            + dbase) + d8);
                    }
                    if (selected_pos[1][k] >= 0) {
                        const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                            + size_t(BK + k);
                        wordB = *((const device uint4*)(v_base
                            + physical_row * size_t(values_strides[2])
                            + dbase) + d8);
                    }
                }
                vnextA[i] = wordA;
                vnextB[i] = wordB;
            }
            {
                const device float* src = score_row;
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < TK; ++j) {
                    Frag::load(Snext.frag_at(0, j), src + j * kFragSize, padded_tokens, 1);
                }
            }

            for (int t0 = 0; t0 < n_tiles; t0 += 2) {
                const int t1 = t0 + 1;
                const bool has1 = t1 < n_tiles;
                const int buf0 = t0 & 3;
                const int buf1 = t1 & 3;
                const int bank0 = t0 & 3;
                const int bank1 = t1 & 3;
                const int t2 = t0 + 2;
                const int t3 = t1 + 2;

                // Stage this pair's KVs and score tile t0.
                STEEL_PRAGMA_UNROLL
                for (int i = 0; i < VPT; ++i) {
                    const int elem = lane + i * tgp_size;
                    if (elem < V_ELEMS) {
                        const int k = elem / (DC / 8);
                        const int d8 = elem - k * (DC / 8);
                        *((threadgroup uint4*)(KVs[buf0] + k * LDV) + d8) = vnextA[i];
                    }
                }
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < decltype(Stile)::kNumFrags; ++i) {
                    Stile.val_frags[i] = Snext.val_frags[i];
                }
                if (has1) {
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            *((threadgroup uint4*)(KVs[buf1] + k * LDV) + d8) = vnextB[i];
                        }
                    }
                }
                // Positions for the NEXT pair (tiles t2, t3) -> banks t2&3, t3&3.
                for (int hh = 0; hh < 2; ++hh) {
                    const int tile = hh == 0 ? t2 : t3;
                    if (tile < n_tiles) {
                        const int slot = tile * BK + lane;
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
                        selected_pos[tile & 3][lane] = k_pos;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Issue tile t1's score load early; tile t0's compute covers it.
                if (has1) {
                    const device float* src1 = score_row + size_t(t1 * BK);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; ++j) {
                        Frag::load(Snext.frag_at(0, j), src1 + j * kFragSize, padded_tokens, 1);
                    }
                }

                // ---- compute tile t0 (identical math to the original loop) ----
                {
                    const int buf = buf0;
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
                                if (selected_pos[bank0][col_pos + e] < 0) {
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

                if (has1) {
                    // ---- compute tile t1 ----
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < decltype(Stile)::kNumFrags; ++i) {
                        Stile.val_frags[i] = Snext.val_frags[i];
                    }
                    const int buf = buf1;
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
                                if (selected_pos[bank1][col_pos + e] < 0) {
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

                // Prefetch the NEXT pair: V words for t2/t3 and scores for t2
                // (t3's scores are re-loaded inside the next iteration).
                if (t2 < n_tiles || t3 < n_tiles) {
                    const int base2 = t2 * BK;
                    STEEL_PRAGMA_UNROLL
                    for (int i = 0; i < VPT; ++i) {
                        const int elem = lane + i * tgp_size;
                        uint4 wordA = uint4(0);
                        uint4 wordB = uint4(0);
                        if (elem < V_ELEMS) {
                            const int k = elem / (DC / 8);
                            const int d8 = elem - k * (DC / 8);
                            if (t2 < n_tiles && selected_pos[t2 & 3][k] >= 0) {
                                const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                                    + size_t(base2 + k);
                                wordA = *((const device uint4*)(v_base
                                    + physical_row * size_t(values_strides[2])
                                    + dbase) + d8);
                            }
                            if (t3 < n_tiles && selected_pos[t3 & 3][k] >= 0) {
                                const size_t physical_row = size_t(q_pos) * size_t(selected_tokens)
                                    + size_t(base2 + BK + k);
                                wordB = *((const device uint4*)(v_base
                                    + physical_row * size_t(values_strides[2])
                                    + dbase) + d8);
                            }
                        }
                        vnextA[i] = wordA;
                        vnextB[i] = wordB;
                    }
                }
                if (t2 < n_tiles) {
                    const device float* src2 = score_row + size_t(t2 * BK);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; ++j) {
                        Frag::load(Snext.frag_at(0, j), src2 + j * kFragSize, padded_tokens, 1);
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
