// Copyright © 2026 Eigen Labs.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// One launch for every n-gram row of a decode or verify window
/// (`Qwen4ExpPLEShardGather.scaledValues`).
///
/// The resident table's 128 row shards are separate buffers and one kernel
/// binds at most 31, so the scaled gather launches once per n-gram column (16
/// launches) and stacks the 16 outputs (16 copies). At load the shards are
/// copied into nine contiguous groups (about 1.4 GB each, one group at a time)
/// and every shard module then holds views of its group's rows, the same
/// values. One kernel binds the nine groups, and thread `i` selects id `i`'s
/// group and row and writes row `i` of the stacked result with the per-column
/// kernel's expressions (`scale * d + bias`, then `* weightScale`, on the
/// same bf16 operands).
///
/// A load-time check compares the result with the per-column launches bit for
/// bit (every column's first and last row, every shard's first and last row,
/// random ids of every column); a mismatch keeps the per-column launches.
/// Kill switch: `DARKBLOOM_QWEN4_PLE_GROUPED_GATHER=0`.
enum Qwen4ExpPLEGroupedGather {
    static let environmentKey = "DARKBLOOM_QWEN4_PLE_GROUPED_GATHER"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Groups one launch binds: three buffers each, plus the ids, the group
    /// offsets and two outputs, within Metal's 31 buffer arguments.
    static let maxGroups = 9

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

    private static let kernelLock = NSLock()
    nonisolated(unsafe) private static var kernels: [Int: MLXFast.MLXFastKernel] = [:]

    static func scaledKernel(groups: Int) -> MLXFast.MLXFastKernel {
        precondition(groups >= 1 && groups <= maxGroups, "PLE grouped gather \(groups)")
        return kernelLock.withLock {
            if let kernel = kernels[groups] { return kernel }
            let names = ["w", "s", "b"].flatMap { kind in (0 ..< groups).map { "\(kind)\($0)" } }
            let kernel = MLXFast.metalKernel(
                name: "qwen4_ple_grouped_gather_scaled_\(groups)",
                inputNames: ["idx", "meta", "ws"] + names,
                outputNames: ["out"],
                source: scaledSource(groups: groups),
                ensureRowContiguous: true)
            kernels[groups] = kernel
            return kernel
        }
    }

    /// One thread per id. `meta` holds the groups' first table rows and the
    /// table's row count. The body after the row select is the per-column
    /// scaled kernel's (`Qwen4ExpPLEShardGather.scaledSource`); an id outside
    /// the table (impossible for hashed ids) gets zero scales and biases, as
    /// there.
    static func scaledSource(groups: Int) -> String {
        let select = (0 ..< groups).map { k in
            let condition = k == groups - 1 ? "true" : "row < meta[\(k + 1)]"
            let keyword = k == 0 ? "if" : "else if"
            return
                "    \(keyword) (\(condition)) { w = w\(k); sc = s\(k); bi = b\(k); local = row - meta[\(k)]; }"
        }.joined(separator: "\n")
        return """
                const uint n = thread_position_in_grid.x;
                const int64_t row = idx[n];
                const bool valid = row >= meta[0] && row < meta[\(groups)];
                const device uint32_t* w = w0;
                const device T* sc = s0;
                const device T* bi = b0;
                int64_t local = 0;
                if (valid) {
            \(select)
                }
                constexpr int EMBED = WORDS * 8;
                const T weight_scale = ws[0];
                const device uint8_t* wb = (const device uint8_t*)(w + local * WORDS);
                for (int byte = 0; byte < WORDS * 4; ++byte) {
                    uint val = valid ? uint(wb[byte]) : 0u;
                    for (int i = 0; i < 2; i++) {
                        uint8_t d = (val >> (4 * i)) & 0x0f;
                        const int e = byte * 2 + i;
                        const T scale = valid ? sc[local * GROUPS + e / GS] : T(0.0f);
                        const T bias = valid ? bi[local * GROUPS + e / GS] : T(0.0f);
                        const T v = scale * d + bias;
                        out[int64_t(n) * EMBED + e] = v * weight_scale;
                    }
                }
            """
    }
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
            var views: [MLXArray] = []
            for member in members {
                let rows = member.weight.dim(0)
                let w = weight[start ..< start + rows]
                let s = scales[start ..< start + rows]
                let b = biases[start ..< start + rows]
                eval(w, s, b)
                views += [w, s, b]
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

    /// The grouped launch's operands: `[meta, w..., s..., b...]`, each group
    /// bound by its leading rows at its own address (`boundRows`).
    static func groupedOperands(
        groups: [(weight: MLXArray, scales: MLXArray, biases: MLXArray)], shardOffsets: [Int],
        ranges: [Range<Int>]
    ) -> [MLXArray]? {
        guard groups.count == ranges.count, !groups.isEmpty,
            groups.count <= Qwen4ExpPLEGroupedGather.maxGroups
        else { return nil }
        var starts = ranges.map { Int64(shardOffsets[$0.lowerBound]) }
        starts.append(Int64(shardOffsets[ranges.last!.upperBound]))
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
        let meta = MLXArray(starts)
        eval(meta)
        return [meta] + w + s + b
    }
}
