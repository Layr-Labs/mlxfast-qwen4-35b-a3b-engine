// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Pack the original 6-bit target head bytes at model load. Reuse the four-row
// verification tile from 9c0b7393 and its MLX arithmetic (Apple Inc., MIT).
// DARKBLOOM_QWEN4_PACKED_HEAD=0 keeps the original layout.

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

    private struct Bank {
        // Independent handles pin the original descriptors across parameter updates.
        let sources: [MLXArray]
        let identities: [UInt]
        let stream: StreamOrDevice
        let payload: MLXArray
        let launches: [Int: MLXFast.MLXFastKernel.Launch]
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
        return launch([x, bank.payload]).first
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
            guard let payload = Self.pack(
                sources, grid: (32, 8, Self.n / 4), threadGroup: (32, 8, 1),
                outputShapes: [[Self.n / 4, 1664]], outputDTypes: [.uint32]
            ).first else { return nil }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(payload)
            var launches: [Int: MLXFast.MLXFastKernel.Launch] = [:]
            for rows in 2 ... 4 {
                let launch = Self.tile.prepare(
                    template: [("T", DType.bfloat16), ("TC", rows), ("N_SIZE", Self.n)],
                    grid: (32, 2, Self.n / 8), threadGroup: (32, 2, 1),
                    outputShapes: [[1, rows, Self.n]], outputDTypes: [.bfloat16])
                var inputs = [MLXArray]()
                for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                    let x = (MLXRandom.normal(
                        [1, rows, 2048], key: MLXRandom.key(UInt64(0x4844_3600 + 16 * rows + i)))
                        * scale).asType(.bfloat16)
                    guard let reference = Qwen4ExpAffineQMV.tryMatmul(
                        x: x, weight: sources[0], scales: sources[1], biases: sources[2],
                        bits: 6, groupSize: 64, multiToken: true,
                        multiTokenRows: Qwen4ExpMultirowHead.rowsPerSimdgroup, tile: true),
                        let result = launch([x, payload]).first,
                        result.shape == reference.shape, result.dtype == reference.dtype
                    else {
                        break
                    }
                    try error.check()
                    let same = all(result.view(dtype: .uint16) .== reference.view(dtype: .uint16))
                    try checkedEval(same)
                    guard same.item(Bool.self) else { break }
                    inputs.append(x)
                }
                guard inputs.count == 3 else { continue }
                let faster = try Qwen4ExpKernelChoice.preferAlternative(
                    "6-bit head rows=\(rows)", outputs: 1
                ) { packed, i in
                    if packed { return launch([inputs[i], payload]) }
                    guard let ref = Qwen4ExpAffineQMV.tryMatmul(
                        x: inputs[i], weight: sources[0], scales: sources[1], biases: sources[2],
                        bits: 6, groupSize: 64, multiToken: true,
                        multiTokenRows: Qwen4ExpMultirowHead.rowsPerSimdgroup, tile: true)
                    else { return [] }
                    return [ref]
                }
                try error.check()
                if faster { launches[rows] = launch }
            }
            guard !launches.isEmpty else { return nil }
            return Bank(
                sources: sources, identities: ids, stream: stream,
                payload: payload, launches: launches)
        }
        lock.withLock { checked = bank }
        let widths = bank?.launches.keys.sorted() ?? []
        FileHandle.standardError.write(
            Data("[qwen4-packed-head] selected widths \(widths), others use the original path\n".utf8))
    }

    private static let pack = MLXFast.metalKernel(
        name: "qwen4_pack_head_6bit",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packSource, ensureRowContiguous: true)

    private static let tile = MLXFast.metalKernel(
        name: "qwen4_packed_head_r4",
        inputNames: ["x", "bank"], outputNames: ["y"],
        source: tileSource, header: dotHeader,
        ensureRowContiguous: true)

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

    // Qwen4ExpAffineQMV and TileR4 specialized to two 6-bit packs.
    // MLX is Copyright © 2023 Apple Inc. and licensed under the MIT License.
    private static let dotHeader = """
        using namespace metal;

        template <typename T>
        inline float load_head_input(const device T* x, thread float* xt) {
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
            sums[t] = load_head_input<T>(x + t * 2048 + k * 256 + lane * 8, xv[t]);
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
