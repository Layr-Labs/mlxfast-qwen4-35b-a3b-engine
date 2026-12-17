// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Pack the original 6-bit target head bytes at model load. Reuse the four-row
// verification tile from 9c0b7393 and its MLX arithmetic (Apple Inc., MIT).
// Apply benbuschmann's cb073720 activation preparation to cba9deab's packed bank.
// The compact trial pairs tiles at width two (7fd109f0) and shares factors as in VerifyTile8.
// DARKBLOOM_QWEN4_PACKED_HEAD=0 keeps the original layout.
// DARKBLOOM_QWEN4_PACKED_HEAD_PREP=0 keeps the original two-way choice.
// DARKBLOOM_QWEN4_PACKED_HEAD_COMPACT=0 keeps the three-way choice.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpPackedHead: @unchecked Sendable {
    private static let n = 248_320
    private static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PACKED_HEAD"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let prepEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PACKED_HEAD_PREP"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private static let compactEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PACKED_HEAD_COMPACT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct Route {
        let tile: MLXFast.MLXFastKernel.Launch
        let prep: MLXFast.MLXFastKernel.Launch?
        let compact: Bool

        func run(_ x: MLXArray, _ payload: MLXArray) -> MLXArray? {
            let input: MLXArray
            if let prep {
                let terms = prep([x])
                guard terms.count == 1, terms[0].shape == [x.dim(1), 8, compact ? 256 : 288],
                    terms[0].dtype == (compact ? .uint32 : .float32)
                else { return nil }
                input = terms[0]
            } else {
                input = x
            }
            let result = tile([input, payload])
            guard result.count == 1, result[0].shape == [1, x.dim(1), Qwen4ExpPackedHead.n],
                result[0].dtype == .bfloat16
            else { return nil }
            return result[0]
        }
    }

    private struct Bank {
        // Independent handles pin the original descriptors across parameter updates.
        let sources: [MLXArray]
        let identities: [UInt]
        let stream: StreamOrDevice
        let payload: MLXArray
        let launches: [Int: Route]
    }

    private let lock = NSLock()
    private var checked: Bank?

    private static func identities(_ arrays: [MLXArray]) -> [UInt]? {
        var ids: [UInt] = []
        for array in arrays {
            var id: UInt = 0
            var canCache = false
            guard _mlx_array_constant_cache_identity(&id, &canCache, array.ctx) == 0,
                canCache
            else { return nil }
            ids.append(id)
        }
        return ids
    }

    func apply(_ head: QuantizedLinear, x: MLXArray, biases: MLXArray) -> MLXArray? {
        guard x.ndim == 3, x.dim(0) == 1, x.dim(2) == 2048, x.dtype == .bfloat16,
            head.bits == 6, head.groupSize == 64, head.globalScale == nil,
            let bank = lock.withLock({ checked }), let launch = bank.launches[x.dim(1)],
            bank.stream == .default,
            Self.identities([head.weight, head.scales, biases]) == bank.identities
        else { return nil }
        return launch.run(x, bank.payload)
    }

    /// Compare every unmasked logit with the promoted target projection.
    /// Only publish successful widths, and never evaluate while holding the lock.
    func prepare(_ linear: Linear) {
        lock.withLock { checked = nil }
        guard Self.enabled, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpTileQMV.enabledInProcess,
            !Qwen4ExpTileR4.enabledBanks.contains(.head),
            let head = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: head)) == ObjectIdentifier(QuantizedLinear.self),
            head.mode == .affine, head.bits == 6, head.groupSize == 64,
            head.bias == nil, head.globalScale == nil, let biases = head.biases,
            head.weight.dtype == .uint32, head.weight.shape == [Self.n, 384],
            head.scales.dtype == .bfloat16, head.scales.shape == [Self.n, 32],
            biases.dtype == .bfloat16, biases.shape == head.scales.shape
        else { return }

        let sources = [head.weight, head.scales, biases].map { array -> MLXArray in
            var copy = mlx_array_new()
            mlx_array_set(&copy, array.ctx)
            return MLXArray(copy)
        }
        guard let ids = Self.identities(sources) else { return }
        let stream = StreamOrDevice.default
        let bank: Bank? = try? withError { error -> Bank? in
            let packed = Self.pack(
                sources, grid: (32, 8, Self.n / 4), threadGroup: (32, 8, 1),
                outputShapes: [[Self.n / 4, 1664]], outputDTypes: [.uint32]
            )
            try error.check()
            guard packed.count == 1, let payload = packed.first,
                payload.shape == [Self.n / 4, 1664], payload.dtype == .uint32
            else { return nil }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(payload)
            func stock(_ x: MLXArray, tile: Bool = true) -> MLXArray? {
                Qwen4ExpAffineQMV.tryMatmul(
                    x: x, weight: sources[0], scales: sources[1], biases: sources[2],
                    bits: 6, groupSize: 64, multiToken: tile,
                    multiTokenRows: Qwen4ExpMultirowHead.rowsPerSimdgroup, tile: tile)
            }
            var launches: [Int: Route] = [:]
            for rows in 2 ... 4 {
                let tile = Self.tile.prepare(
                    template: [("T", DType.bfloat16), ("TC", rows), ("N_SIZE", Self.n)],
                    grid: (32, 2, Self.n / 8), threadGroup: (32, 2, 1),
                    outputShapes: [[1, rows, Self.n]], outputDTypes: [.bfloat16])
                try error.check()
                let direct = Route(tile: tile, prep: nil, compact: false)
                var inputs = [MLXArray]()
                for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                    let x =
                        (MLXRandom.normal(
                            [1, rows, 2048], key: MLXRandom.key(UInt64(0x4844_3600 + 16 * rows + i))
                        )
                        * scale).asType(.bfloat16)
                    guard let reference = stock(x), let result = direct.run(x, payload),
                        result.shape == reference.shape, result.dtype == reference.dtype
                    else {
                        break
                    }
                    try error.check()
                    let same = all(result.view(dtype: .uint16) .== reference.view(dtype: .uint16))
                    try error.check()
                    try checkedEval(same)
                    guard same.item(Bool.self) else { break }
                    inputs.append(x)
                }
                guard inputs.count == 3 else { continue }
                func wins(_ candidate: Route, over baseline: Route?, _ label: String) throws -> Bool
                {
                    try Qwen4ExpKernelChoice.preferAlternative(label, outputs: 1) {
                        alternative, i in
                        let x = inputs[i]
                        let result: MLXArray?
                        if let route = alternative ? candidate : baseline {
                            result = route.run(x, payload)
                        } else {
                            result = stock(x)
                        }
                        guard let result, result.shape == [1, rows, Self.n],
                            result.dtype == .bfloat16
                        else {
                            if candidate.prep == nil { return [] }
                            throw MLXError.caught("Invalid prepared head trial")
                        }
                        return [result]
                    }
                }
                let label = "6-bit head rows=\(rows)"
                let faster = try wins(direct, over: nil, label)
                try error.check()
                if faster { launches[rows] = direct }
                guard Self.prepEnabled else { continue }

                // A close loss still leaves a checked route to beat. An invalid
                // trial ends the search at this width and keeps the incumbent.
                var opponents: [(String, Route?)] = [("stock", nil), ("packed", direct)]
                if faster { opponents.reverse() }
                func challenge(_ compact: Bool, _ probe: ErrorBox) throws -> (Route, Bool)? {
                    let prep = (compact ? Self.compactPrep : Self.prep).prepare(
                        grid: (32, 8, rows), threadGroup: (32, 1, 1),
                        outputShapes: [[rows, 8, compact ? 256 : 288]],
                        outputDTypes: [compact ? .uint32 : .float32])
                    try probe.check()
                    let projection =
                        compact
                        ? Self.compactTile.prepare(
                            template: [("T", DType.bfloat16), ("TC", rows), ("N_SIZE", Self.n)],
                            grid: (32, 2, Self.n / (rows == 2 ? 16 : 8)), threadGroup: (32, 2, 1),
                            outputShapes: [[1, rows, Self.n]], outputDTypes: [.bfloat16]) : tile
                    try probe.check()
                    let candidate = Route(tile: projection, prep: prep, compact: compact)
                    for x in inputs {
                        guard let y = candidate.run(x, payload), let reference = stock(x)
                        else { return nil }
                        try probe.check()
                        guard reference.shape == y.shape, reference.dtype == y.dtype
                        else { return nil }
                        var singles = [MLXArray]()
                        for t in 0 ..< rows {
                            guard let single = stock(x[0..., t ..< t + 1, 0...], tile: false)
                            else { return nil }
                            try probe.check()
                            guard single.shape == [1, 1, Self.n], single.dtype == y.dtype
                            else { return nil }
                            singles.append(single)
                        }
                        let bits = y.view(dtype: .uint16)
                        let same = all(bits .== reference.view(dtype: .uint16))
                        let serial = all(
                            bits .== concatenated(singles, axis: 1).view(dtype: .uint16))
                        try probe.check()
                        try checkedEval([same, serial])
                        guard same.item(Bool.self), serial.item(Bool.self) else { return nil }
                    }
                    let name = compact ? "compact" : "prep"
                    for (opponent, baseline) in opponents {
                        let won = try wins(
                            candidate, over: baseline, "\(label) \(name) vs \(opponent)")
                        try probe.check()
                        guard won else { return (candidate, false) }
                    }
                    return (candidate, true)
                }
                guard let (prepared, won) = try? withError({ try challenge(false, $0) })
                else { continue }
                if won { launches[rows] = prepared }
                guard Self.compactEnabled else { continue }
                opponents.insert(("prep", prepared), at: won ? 0 : opponents.count)
                if let (compact, winsAll) = try? withError({ try challenge(true, $0) }), winsAll {
                    launches[rows] = compact
                }
            }
            guard !launches.isEmpty else { return nil }
            return Bank(
                sources: sources, identities: ids, stream: stream,
                payload: payload, launches: launches)
        }
        lock.withLock { checked = bank }
        let widths = bank?.launches.keys.sorted() ?? []
        let prepared = widths.filter { bank?.launches[$0]?.prep != nil }
        let compact = widths.filter { bank?.launches[$0]?.compact == true }
        let message =
            "[qwen4-packed-head] selected widths \(widths), "
            + "prepared inputs \(prepared), compact \(compact)\n"
        FileHandle.standardError.write(Data(message.utf8))
    }

    private static let pack = MLXFast.metalKernel(
        name: "qwen4_pack_head_6bit",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packSource, ensureRowContiguous: true)

    private static let prep = MLXFast.metalKernel(
        name: "qwen4_packed_head_prep",
        inputNames: ["x"], outputNames: ["terms"],
        source: prepSource, header: dotHeader, ensureRowContiguous: true)

    private static let tile = MLXFast.metalKernel(
        name: "qwen4_packed_head_r4",
        inputNames: ["x", "bank"], outputNames: ["y"],
        source: tileSource, header: dotHeader,
        ensureRowContiguous: true)

    private static let compactPrep = MLXFast.metalKernel(
        name: "qwen4_packed_head_compact_prep",
        inputNames: ["x"], outputNames: ["terms"],
        source: compactPrepSource, header: dotHeader, ensureRowContiguous: true)

    private static let compactTile = MLXFast.metalKernel(
        name: "qwen4_packed_head_compact",
        inputNames: ["x", "bank"], outputNames: ["y"],
        source: compactSource, header: dotHeader, ensureRowContiguous: true)

    // Each four-row tile has eight 768-byte payloads, then 512 bytes of factors.
    // One lane's uint4 and ushort4 contain bytes 0...3 and 4...5 for all four rows.
    // Putting the factors last keeps every payload at a 256-byte offset.
    private static let packSource = """
        const uint lane = thread_position_in_grid.x;
        const uint block = thread_position_in_grid.y;
        const uint tile = thread_position_in_grid.z;
        device uint* base = bank + tile * 1664;
        device uint* p = base + block * 192;
        const device ushort* src = (const device ushort*)w
            + tile * 4 * 768 + block * 96 + lane * 3;
        uint4 first;
        ushort4 last;
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 4; ++r) {
          const device ushort* v = src + r * 768;
          first[r] = as_type<uint>(ushort2(v[0], v[1]));
          last[r] = v[2];
        }
        ((device uint4*)p)[lane] = first;
        ((device ushort4*)(p + 128))[lane] = last;
        if (lane < 16) {
          const uint index = (tile * 4 + lane % 4) * 32 + block * 4 + lane / 4;
          base[1536 + block * 16 + lane] = as_type<uint>(ushort2(
              as_type<ushort>(scales[index]), as_type<ushort>(biases[index])));
        }
        """

    // One 256-column block has 32 pairs of float4 and 32 contiguous lane sums.
    private static let prepSource = """
        const uint lane = thread_position_in_grid.x;
        const uint block = thread_position_in_grid.z * 8 + thread_position_in_grid.y;
        device float* p = terms + block * 288;
        float xt[8];
        p[256 + lane] = load_head_input(x, block, lane, xt);
        device float4* v = (device float4*)p + 2 * lane;
        v[0] = float4(xt[0], xt[1], xt[2], xt[3]);
        v[1] = float4(xt[4], xt[5], xt[6], xt[7]);
        """

    // Qwen4ExpAffineQMV and TileR4 specialized to two 6-bit packs.
    // MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.
    private static let dotHeader = """
        using namespace metal;

        template <typename T>
        inline float load_head_input(const device T* src, uint block, uint lane, thread float* xt) {
            const device T* x = src + block * 256 + lane * 8;
            float sum = 0.0f;
            for (int i = 0; i < 8; i += 4) {
                sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
                xt[i] = x[i];
                xt[i + 1] = x[i + 1] / 64.0f;
                xt[i + 2] = x[i + 2] / 16.0f;
                xt[i + 3] = x[i + 3] / 4.0f;
            }
            return sum;
        }

        // MLX specializes the same tile launch on the input dtype. Only the
        // temporary FP32 buffer uses this overload. Factors and output stay T.
        inline float load_head_input(const device float* src, uint block, uint lane, thread float* xt) {
            const device float* p = src + block * 288;
            const device float4* v = (const device float4*)p + 2 * lane;
            const float4 a = v[0], b = v[1];
            xt[0] = a.x; xt[1] = a.y; xt[2] = a.z; xt[3] = a.w;
            xt[4] = b.x; xt[5] = b.y; xt[6] = b.z; xt[7] = b.w;
            return p[256 + lane];
        }

        inline float head_dot(const thread float* wf, const thread float* xt,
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
        """

    // Keep x0 and x4 in their original BF16 bits. Each of the two uint4
    // planes is contiguous across lanes. The scaled values and sum stay FP32.
    private static let compactPrepSource = """
        const uint lane = thread_position_in_grid.x;
        const uint block = thread_position_in_grid.z * 8 + thread_position_in_grid.y;
        float xt[8];
        const float sum = load_head_input(x, block, lane, xt);
        const uint i = block * 256 + lane * 8;
        const uint raw = as_type<uint>(ushort2(as_type<ushort>(x[i]), as_type<ushort>(x[i + 4])));
        device uint4* p = (device uint4*)terms + block * 64 + lane;
        p[0] = uint4(raw, as_type<uint>(xt[1]), as_type<uint>(xt[2]), as_type<uint>(xt[3]));
        p[32] = as_type<uint4>(float4(sum, xt[5], xt[6], xt[7]));
        """

    // One lane owns the four scale/bias pairs for one of 32 groups.
    // Keep R * TC <= 16, including when two adjacent R4 tiles share x.
    private static let compactSource = """
        constexpr int tiles = TC == 2 ? 2 : 1;
        constexpr int rows = tiles * 4;
        static_assert(TC >= 2 && TC <= 4 && rows * TC <= 16 && TC * 8 <= 80, "bounded tile");
        static_assert(N_SIZE % (2 * rows) == 0, "whole tiles");
        const uint lane = thread_index_in_simdgroup;
        const uint tile = (threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup) * tiles;
        const device uint* base = bank + tile * 1664;
        uint4 factors[tiles];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < tiles; ++j) {
          factors[j] = ((const device uint4*)(base + j * 1664 + 1536))[lane];
        }
        float result[TC][rows] = {};
        _Pragma("clang loop unroll(disable)")
        for (int k = 0; k < 8; ++k) {
          float xv[TC][8], sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            const device uint4* p = (const device uint4*)x + (t * 8 + k) * 64 + lane;
            const uint4 a = p[0];
            const float4 b = as_type<float4>(p[32]);
            const ushort2 raw = as_type<ushort2>(a.x);
            xv[t][0] = float(as_type<T>(raw.x));
            xv[t][1] = as_type<float>(a.y);
            xv[t][2] = as_type<float>(a.z);
            xv[t][3] = as_type<float>(a.w);
            xv[t][4] = float(as_type<T>(raw.y));
            xv[t][5] = b.y; xv[t][6] = b.z; xv[t][7] = b.w;
            sums[t] = b.x;
          }
          const ushort owner = ushort(k * 4 + lane / 8);
          _Pragma("clang loop unroll(full)")
          for (int j = 0; j < tiles; ++j) {
            const device uint* p = base + j * 1664 + k * 192;
            const uint4 first = ((const device uint4*)p)[lane];
            const ushort4 last = ((const device ushort4*)(p + 128))[lane];
            _Pragma("clang loop unroll(full)")
            for (int r = 0; r < 4; ++r) {
              const ushort2 pair = as_type<ushort2>(simd_shuffle(factors[j][r], owner));
              const float s = float(as_type<T>(pair.x));
              const float bias = float(as_type<T>(pair.y));
              const uchar4 a = as_type<uchar4>(first[r]);
              const uchar2 b = as_type<uchar2>(last[r]);
              float wf[12];
              // qmv_unpack_h (77e17e24). Every masked integer fits exactly in half.
              _Pragma("clang loop unroll(full)")
              for (int i = 0; i < 2; ++i) {
                const ushort3 v = i == 0 ? ushort3(a.xyz) : ushort3(uchar3(a.w, b));
                const half3 lo = half3(v & ushort3(0x3f, 0x0f, 0x03));
                const half3 hi = half3(v & ushort3(0xc0, 0xf0, 0xfc));
                wf[i*6] = lo.x; wf[i*6+1] = hi.x;
                wf[i*6+2] = lo.y; wf[i*6+3] = hi.y;
                wf[i*6+4] = lo.z; wf[i*6+5] = hi.z;
              }
              _Pragma("clang loop unroll(full)")
              for (int t = 0; t < TC; ++t) {
                result[t][j * 4 + r] += head_dot(wf, xv[t], s, bias, sums[t]);
              }
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < rows; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0) y[t * N_SIZE + tile * 4 + r] = T(value);
          }
        }
        """

    private static let tileSource = """
        const uint tile = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* base = bank + tile * 1664;
        float result[TC][4] = {};
        for (int k = 0; k < 8; ++k) {
          const device uint* p = base + k * 192;
          const uint4 first = ((const device uint4*)p)[lane];
          const ushort4 last = ((const device ushort4*)(p + 128))[lane];
          const uint4 factors = ((const device uint4*)(base + 1536))[k * 4 + lane / 8];
          float xv[TC][8];
          float sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            sums[t] = load_head_input(x, t * 8 + k, lane, xv[t]);
          }
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            // The twelve original fragments in qmv_unpack<8, 6> order.
            const uchar4 a = as_type<uchar4>(first[r]);
            const uchar2 b = as_type<uchar2>(last[r]);
            float wf[12];
            wf[0] = a.x & 0x3f;
            wf[1] = a.x & 0xc0;
            wf[2] = a.y & 0x0f;
            wf[3] = a.y & 0xf0;
            wf[4] = a.z & 0x03;
            wf[5] = a.z & 0xfc;
            wf[6] = a.w & 0x3f;
            wf[7] = a.w & 0xc0;
            wf[8] = b.x & 0x0f;
            wf[9] = b.x & 0xf0;
            wf[10] = b.y & 0x03;
            wf[11] = b.y & 0xfc;
            const ushort2 pair = as_type<ushort2>(factors[r]);
            const float s = float(as_type<T>(pair.x));
            const float bias = float(as_type<T>(pair.y));
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              result[t][r] += head_dot(wf, xv[t], s, bias, sums[t]);
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < 4; ++r) {
            const float value = simd_sum(result[t][r]);
            if (lane == 0) y[t * N_SIZE + tile * 4 + r] = T(value);
          }
        }
        """
}
