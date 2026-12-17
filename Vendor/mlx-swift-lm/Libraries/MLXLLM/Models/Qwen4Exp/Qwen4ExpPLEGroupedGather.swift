// Copyright © 2026 Eigen Labs.
//
// One-launch parallel WORDS-strided n-gram table gather for every decode,
// verify, and prefill window (`Qwen4ExpPLEShardGather.scaledValues`).
//
// Builds on the 9-group shard consolidation architecture (PR #74): the 128
// resident row shards are consolidated at load time into 9 contiguous groups
// (~1.4 GB each, one group at a time so peak transient overhead is 1 group and
// steady-state footprint is unchanged) and each shard module holds zero-copy
// views into its group. One single Metal launch binds all 9 groups (31 buffers)
// and dispatches `grid = (WORDS, n, 1)` so 32 lanes per row perform coalesced
// 32-bit packed loads and unpack 8 nibbles per thread directly into scaled
// bfloat16 output, with `prepare()` launch caching and bit-exact load-time
// verification against per-column gathers.
//
// Kill switches:
//   DARKBLOOM_QWEN4_PLE_GROUPED_GATHER=0  (disables consolidation + 1-launch)
//   DARKBLOOM_QWEN4_PLE_GROUPED_PREFILL=0 (keeps per-column gather on prefill)

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpPLEGroupedGather {
    static let environmentKey = "DARKBLOOM_QWEN4_PLE_GROUPED_GATHER"
    static let prefillEnvironmentKey = "DARKBLOOM_QWEN4_PLE_GROUPED_PREFILL"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[environmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static let prefillEnabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[prefillEnvironmentKey]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// Maximum groups one launch binds: 9 * 3 = 27 buffers + idx + meta + ws + out = 31.
    static let maxGroups = 9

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
                name: "qwen4_ple_grouped_gather_scaled_par_\(groups)",
                inputNames: ["idx", "meta", "ws"] + names,
                outputNames: ["out"],
                source: scaledSource(groups: groups),
                ensureRowContiguous: true)
            kernels[groups] = kernel
            return kernel
        }
    }

    struct LaunchKey: Hashable {
        let groups: Int
        let scalesDType: DType
        let words: Int
        let quantGroups: Int
        let groupSize: Int
        let n: Int
        let headEmbedDim: Int
    }

    private static let launchLock = NSLock()
    nonisolated(unsafe) private static var launchCache: [LaunchKey: MLXFast.MLXFastKernel.Launch] =
        [:]

    static func preparedLaunch(
        groups: Int, scalesDType: DType, words: Int, quantGroups: Int, groupSize: Int,
        n: Int, headEmbedDim: Int
    ) -> MLXFast.MLXFastKernel.Launch {
        let key = LaunchKey(
            groups: groups, scalesDType: scalesDType, words: words,
            quantGroups: quantGroups, groupSize: groupSize, n: n, headEmbedDim: headEmbedDim)
        if let cached = launchLock.withLock({ launchCache[key] }) {
            return cached
        }
        // Acquire kernel strictly OUTSIDE launchLock to prevent lock nesting.
        let kernel = scaledKernel(groups: groups)
        let tgX = min(words, 64)
        let tgY = max(1, min(n, 256 / tgX))
        let built = kernel.prepare(
            template: [
                ("T", scalesDType), ("WORDS", words),
                ("GROUPS", quantGroups), ("GS", groupSize),
            ],
            grid: (words, n, 1),
            threadGroup: (tgX, tgY, 1),
            outputShapes: [[n, headEmbedDim]],
            outputDTypes: [scalesDType])
        launchLock.withLock {
            if launchCache.count < 128 {
                launchCache[key] = built
            }
        }
        return built
    }

    /// Parallel WORDS-strided 1-launch gather + dequant + weightScale multiply.
    /// `grid = (WORDS, n, 1)` -> 32 coalesced threads per row, each unpacking
    /// one 32-bit word (8 4-bit nibbles) from a single quantization group.
    static func scaledSource(groups: Int) -> String {
        let select = (0 ..< groups).map { k in
            let condition = k == groups - 1 ? "true" : "row < meta[\(k + 1)]"
            let keyword = k == 0 ? "if" : "else if"
            return
                "    \(keyword) (\(condition)) { w = w\(k); sc = s\(k); bi = b\(k); local = row - meta[\(k)]; }"
        }.joined(separator: "\n")
        return """
                const uint j = thread_position_in_grid.x;
                const uint n = thread_position_in_grid.y;
                const int64_t row = idx[int64_t(n)];
                const bool valid = row >= meta[0] && row < meta[\(groups)];
                const device uint32_t* w = w0;
                const device T* sc = s0;
                const device T* bi = b0;
                int64_t local = 0;
                if (valid) {
            \(select)
                }
                const uint32_t word = valid ? w[local * WORDS + int64_t(j)] : 0u;
                const int e0 = int(j) * 8;
                const int g = e0 / GS;
                const T scale = valid ? sc[local * GROUPS + g] : T(0.0f);
                const T bias = valid ? bi[local * GROUPS + g] : T(0.0f);
                const T weight_scale = ws[0];
                device T* dst = out + (size_t(n) * size_t(WORDS) + size_t(j)) * 8;
                {
                    #pragma clang fp reassociate(off)
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < 8; ++i) {
                        const uint8_t d = uint8_t((word >> (4 * i)) & 0x0fu);
                        const T v = scale * d + bias;
                        dst[i] = v * weight_scale;
                    }
                }
            """
    }
}

extension Qwen4ExpPLEShardGather {
    /// Copies resident shards into `Qwen4ExpPLEGroupedGather.maxGroups` contiguous
    /// groups one group at a time and updates each shard module to hold zero-copy
    /// views into its group.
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

    static func groupedOperands(
        groups: [(weight: MLXArray, scales: MLXArray, biases: MLXArray)],
        shardOffsets: [Int],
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
            guard let bw = boundRows(group.weight),
                let bs = boundRows(group.scales),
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
