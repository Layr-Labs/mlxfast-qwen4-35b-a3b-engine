// Copyright © 2026 Eigen Labs.
// Group partitioning and consolidation adapted from ArthurOstapenko, PR 64.
// The fused lookup computes the hash, selects the group and produces bf16
// embeddings in one dispatch. Its input is history, never a host token copy.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPLEGroupedGather {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PLE_FUSED_LOOKUP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    // Eight groups use 24 data buffers, history, geometry, scale and one output.
    static let maxGroups = 8


    /// Contiguous shard ranges, as even as possible.
    static func partition(shards: Int, groups: Int) -> [Range<Int>] {
        let count = min(max(groups, 1), shards)
        guard count > 0 else { return [] }
        let base = shards / count
        let extra = shards % count
        var ranges: [Range<Int>] = []
        var start = 0
        for group in 0 ..< count {
            let size = base + (group < extra ? 1 : 0)
            ranges.append(start ..< start + size)
            start += size
        }
        return ranges
    }


    struct PlanKey: Hashable {
        let window: Int
        let length: Int
    }

    /// One object per bound resident table. Only dimensions enter the plan key.
    /// The table, layout and scale are fixed over the lifetime of this object.
    final class Lookup {
        private let kernel: MLXFast.MLXFastKernel
        private let inputs: [MLXArray]
        private let layout: Qwen4ExpPLEShardGather.Layout
        private let tables: Qwen4ExpNGramTables
        private let lock = NSLock()
        private var plans: [PlanKey: MLXFast.MLXFastKernel.Launch] = [:]
        let scale: MLXArray

        init(operands: [MLXArray], starts: [Int], scale: MLXArray,
            tables: Qwen4ExpNGramTables, layout: Qwen4ExpPLEShardGather.Layout)
        {
            self.layout = layout
            self.tables = tables
            self.scale = scale
            // [group starts..., multipliers..., head sizes..., head starts...]
            var meta = starts.map { Int64($0) }
            meta.append(contentsOf: tables.multipliers)
            meta.append(contentsOf: tables.headVocabSizes.map { Int64($0) })
            meta.append(contentsOf: tables.headOffsets.map { Int64($0) })
            let geometry = MLXArray(meta)
            eval(geometry)
            self.inputs = [geometry, scale.reshaped(1)] + operands
            self.kernel = Qwen4ExpPLEGroupedGather.kernel
        }

        private func plan(_ key: PlanKey) -> MLXFast.MLXFastKernel.Launch {
            if let hit = lock.withLock({ plans[key] }) { return hit }
            let heads = tables.ngramHeads
            let launch = kernel.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("NG", tables.ngramSize),
                    ("HPN", tables.headsPerNgram), ("EOS", tables.eosTokenId),
                    ("WORDS", layout.words), ("GROUPS", layout.groups),
                    ("GS", layout.groupSize), ("L", key.length), ("W", key.window),
                ],
                grid: (32, heads * key.window, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, key.window, tables.embedDim]], outputDTypes: [.bfloat16])
            return lock.withLock {
                if let hit = plans[key] { return hit }
                if plans.count < 24 { plans[key] = launch }
                return launch
            }
        }

        func apply(history: MLXArray, width: Int) -> MLXArray {
            let dispatch = plan(PlanKey(window: width, length: history.dim(1)))
            return dispatch([history] + inputs)[0]
        }

        /// Compare with the ordinary GPU n-gram and windowed affine paths.
        /// Exercise both sides of EOS, all accepted widths and a longer row.
        func check(_ gather: Qwen4ExpPLEShardGather, shards: [Embedding]) -> Bool {
            for width in [1, 2, 3, 4, 33] {
                let n = width + tables.contextLen
                let eos = Int64(tables.eosTokenId)
                var tokens = (0 ..< n).map { Int64((137 + 7919 * $0) % 98317) }
                for p in stride(from: 1, to: n, by: 7) { tokens[p] = eos }
                if width == 3 { tokens[n - 1] = eos }
                let history = MLXArray(tokens).reshaped(1, n)
                let ids = Qwen4ExpNGramIDs.gpuIds(
                    history: history, inputWidth: width, tables: tables)
                guard let ordinary = gather.values(ids, shards: shards) else { return false }
                let reference = (ordinary.reshaped(1, width, tables.embedDim) * scale)
                    .view(dtype: .uint16)
                let candidate = apply(history: history, width: width).view(dtype: .uint16)
                guard reference.shape == candidate.shape,
                    all(reference .== candidate).item(Bool.self) else { return false }
            }
            return true
        }
    }


    private static let kernel: MLXFast.MLXFastKernel = {
        let names = ["w", "s", "b"].flatMap { kind in
            (0 ..< maxGroups).map { "\(kind)\($0)" }
        }
        let select = (0 ..< maxGroups).map { k in
            let guardText = k == maxGroups - 1 ? "true" : "row < geo[\(k + 1)]"
            let keyword = k == 0 ? "if" : "else if"
            return "\(keyword) (\(guardText)) { wt = w\(k); sc = s\(k); bi = b\(k); offset = row - geo[\(k)]; }"
        }.joined(separator: "\n")
        return MLXFast.metalKernel(
            name: "qwen4_ple_history_affine8",
            inputNames: ["hist", "geo", "ws"] + names, outputNames: ["out"],
            source: """
                constexpr int H = (NG - 1) * HPN;
                const uint lane = thread_position_in_grid.x;
                const int j = int(thread_position_in_grid.y);
                const int h = j % H;
                const int p = L - W + j / H;
                const int n = 2 + h / HPN;
                // The same history is used for every lane of the SIMD group.
                // All products wrap in u64, as in the verified n-gram kernel.
                int64_t mixed = 0;
                bool ended = false;
                const int64_t eos = int64_t(EOS);
                for (int k = 0; k < n; ++k) {
                    int64_t token = eos;
                    if (!ended && p >= k) {
                        token = hist[p - k];
                        ended = k > 0 && token == eos;
                    }
                    const int64_t term = int64_t(uint64_t(token) * uint64_t(geo[9 + k]));
                    mixed ^= term;
                }
                const int64_t count = geo[9 + NG + h];
                int64_t r = mixed % count;
                if (r < 0) { r += count; }
                const int64_t row = r + geo[9 + NG + H + h];
                const device uint32_t* wt = w0;
                const device T* sc = s0;
                const device T* bi = b0;
                int64_t offset = 0;
                \(select)
                const T factor = ws[0];
                for (uint quad = lane; quad < uint(WORDS * 2); quad += 32u) {
                    const uint first = 4u * quad;
                    const uint word = wt[offset * WORDS + (quad >> 1)];
                    const uint data4 = word >> ((quad & 1u) * 16u);
                    const int64_t gi = offset * GROUPS + int64_t(first / uint(GS));
                    const T scale = sc[gi];
                    const T bias = bi[gi];
                    for (uint i = 0; i < 4; ++i) {
                        const uint8_t d = uint8_t((data4 >> (4u * i)) & 15u);
                        const T v = scale * d + bias;
                        out[int64_t(j) * (WORDS * 8) + first + i] = v * factor;
                    }
                }
                """,
            ensureRowContiguous: true)
    }()
}


extension Qwen4ExpPLEShardGather {
    /// Copies the shards into `Qwen4ExpPLEGroupedGather.maxGroups` contiguous
    /// groups and points every shard module at views of its group's rows (the
    /// same values). Load time, before any binding; one group at a time, so
    /// at most one group's copy is alive beside the shards it replaces.
    /// Returns the groups' arrays, or nil (nothing changed) where the shards
    /// do not share one affine layout.
    func consolidate(_ shards: [Embedding]) -> [(
        weight: MLXArray, scales: MLXArray, biases: MLXArray
    )]? {
        guard shards.count == shardOffsets.count - 1, !shards.isEmpty else { return nil }
        var quantized: [QuantizedEmbedding] = []
        quantized.reserveCapacity(shards.count)
        for (index, shard) in shards.enumerated() {
            guard let q = shard as? QuantizedEmbedding, q.mode == .affine,
                q.globalScale == nil, let biases = q.biases,
                q.weight.ndim == 2, q.scales.ndim == 2, biases.shape == q.scales.shape,
                q.weight.dtype == .uint32, q.scales.dtype == biases.dtype,
                q.weight.dim(0) == shardOffsets[index + 1] - shardOffsets[index],
                q.scales.dim(0) == q.weight.dim(0)
            else { return nil }
            if let first = quantized.first {
                guard q.bits == first.bits, q.groupSize == first.groupSize,
                    q.weight.dim(1) == first.weight.dim(1),
                    q.scales.dim(1) == first.scales.dim(1),
                    q.scales.dtype == first.scales.dtype
                else { return nil }
            }
            quantized.append(q)
        }
        var groups: [(weight: MLXArray, scales: MLXArray, biases: MLXArray)] = []
        for range in Qwen4ExpPLEGroupedGather.partition(
            shards: quantized.count, groups: Qwen4ExpPLEGroupedGather.maxGroups)
        {
            let members = Array(quantized[range])
            let weight = concatenated(members.map(\.weight), axis: 0)
            let scales = concatenated(members.map(\.scales), axis: 0)
            let biases = concatenated(members.map { $0.biases! }, axis: 0)
            eval(weight, scales, biases)
            var start = 0
            for member in members {
                let rows = member.weight.dim(0)
                let w = weight[start ..< start + rows]
                let s = scales[start ..< start + rows]
                let b = biases[start ..< start + rows]
                eval(w, s, b)
                member.update(
                    parameters: ModuleParameters.unflattened([
                        "weight": w, "scales": s, "biases": b,
                    ]))
                start += rows
            }
            groups.append((weight, scales, biases))
        }
        return groups
    }

    // Store actual whole group arrays through the lifetime of the fast path.
    // Each alias is backed by the same evaluated allocation as its table.
    static func fusedOperands(
        _ groups: [(weight: MLXArray, scales: MLXArray, biases: MLXArray)]
    ) -> [MLXArray]? {
        guard groups.count == Qwen4ExpPLEGroupedGather.maxGroups else { return nil }
        var w: [MLXArray] = []
        var s: [MLXArray] = []
        var b: [MLXArray] = []
        for group in groups {
            guard let bw = boundRows(group.weight), let bs = boundRows(group.scales),
                let bb = boundRows(group.biases)
            else { return nil }
            w.append(bw)
            s.append(bs)
            b.append(bb)
        }
        return w + s + b
    }
}
