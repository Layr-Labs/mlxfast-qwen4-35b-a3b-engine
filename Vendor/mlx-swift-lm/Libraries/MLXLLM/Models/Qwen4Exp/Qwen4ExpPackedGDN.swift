// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Value-exact rearranged copy of each GDN layer's fused 8-bit input
// projection (2048 -> 12352, group size 64), verify widths 2 to 4, built at model load from the
// real weights. Design, bank identity pinning, the bit check against the
// current route and the timing choice follow Qwen4ExpPackedHead.swift and
// Qwen4ExpKernelChoice.swift (the 6-bit head copy, 0xplemonade's cba9deab).
// The arithmetic is `qwen4_alu_affine_qmv_tile` at two output rows per SIMD
// group (`aluCopyTileSource`, from Apple's MLX qmv, MIT): the same lane split
// of K, the same `qmv_load_vector`, `qmv_qdot_unpacked`, `simd_sum` and cast.
// DARKBLOOM_QWEN4_PACKED_GDN=0 keeps the original layout.
//
// Layout, one pair of output rows (2p, 2p+1), 4352 bytes:
//  - eight K blocks of 512 bytes. In block k, lane l owns 16 contiguous
//    bytes: its 8 weight bytes of row 2p, then its 8 of row 2p+1 (the bytes the
//    original kernel loads with two 8-byte reads 2 KB apart);
//  - then eight 32-byte factor records. Record k holds, for each of the four
//    scale groups the block covers, the (scale, bias) bf16 pairs of both rows
//    next to each other, so a lane takes them with one 8-byte read instead of
//    four 2-byte reads from two arrays.
// The bytes moved are the same; the lane issues 2 loads per K block instead
// of 6. Whether that is faster is decided at load by timing, per width.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpPackedGDN: @unchecked Sendable {
    static let shared = Qwen4ExpPackedGDN()

    private static let n = 12_352
    private static let k = 2048
    private static let widths = [2, 3, 4]

    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PACKED_GDN"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct Bank {
        // Independent handles pin the original descriptors across parameter updates.
        let sources: [MLXArray]
        let identities: [UInt]
        let payload: MLXArray
        let widths: Set<Int>
    }

    private let lock = NSLock()
    private var banks: [UInt: Bank] = [:]
    private var tried: Set<UInt> = []
    /// Widths the timing chose on the representative (first) layer; nil before.
    private var chosen: Set<Int>?
    private var launches: [Int: MLXFast.MLXFastKernel.Launch] = [:]
    private let stream = StreamOrDevice.default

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

    /// Returns the packed payload when this linear and width will run through `PackedGDN`,
    /// so `Qwen4ExpWeightWarm` touches the bytes that will actually be read.
    func warmWeight(for linear: Linear, rows: Int) -> MLXArray? {
        guard Self.enabled, (2 ... 4).contains(rows), let layer = linear as? QuantizedLinear,
            let biases = layer.biases,
            let ids = Self.identities([layer.weight, layer.scales, biases]),
            let bank = lock.withLock({ banks[ids[0]] }),
            bank.identities == ids, bank.widths.contains(rows), stream == .default
        else { return nil }
        return bank.payload
    }

    /// The packed projection of `x` ([1, rows, 2048] bf16, rows 2 ... 4) for a
    /// prepared bank at a selected width, else nil (the caller's route).
    func apply(weight: MLXArray, scales: MLXArray, biases: MLXArray, x: MLXArray) -> MLXArray? {
        guard Self.enabled, x.ndim == 3, x.dim(0) == 1, x.dim(2) == Self.k, x.dtype == .bfloat16
        else { return nil }
        let rows = x.dim(1)
        guard let ids = Self.identities([weight, scales, biases]) else { return nil }
        let found: (Bank, MLXFast.MLXFastKernel.Launch)? = lock.withLock {
            guard let bank = banks[ids[0]], bank.widths.contains(rows),
                let launch = launches[rows]
            else { return nil }
            return (bank, launch)
        }
        guard let (bank, launch) = found, bank.identities == ids, stream == .default
        else { return nil }
        return launch([x, bank.payload]).first
    }

    /// Pack, bit-check and (on the first layer) time one fused in-projection.
    /// Only successful widths are published; copies that are not used are freed.
    func prepare(
        _ linear: Linear, referenceWindow: ((Int) -> Qwen4ExpVerifyTile8.Window?)? = nil
    ) {
        guard Self.enabled, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMM.isEnabled(), Qwen4ExpTileQMV.enabledInProcess,
            !Qwen4ExpTileR4.enabledBanks.contains(.inproj),
            let layer = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: layer)) == ObjectIdentifier(QuantizedLinear.self),
            layer.mode == .affine, layer.bits == 8, layer.groupSize == 64,
            layer.bias == nil, layer.globalScale == nil, let biases = layer.biases,
            layer.weight.dtype == .uint32, layer.weight.shape == [Self.n, Self.k / 4],
            layer.scales.dtype == .bfloat16, layer.scales.shape == [Self.n, Self.k / 64],
            biases.dtype == .bfloat16, biases.shape == layer.scales.shape
        else { return }

        let sources = [layer.weight, layer.scales, biases].map { array -> MLXArray in
            var copy = mlx_array_new()
            mlx_array_set(&copy, array.ctx)
            return MLXArray(copy)
        }
        guard let ids = Self.identities(sources) else { return }
        let skip = lock.withLock { () -> Bool in
            if tried.contains(ids[0]) { return true }
            tried.insert(ids[0])
            return false
        }
        if skip { return }
        // After the representative layer chose nothing, no later layer packs.
        let decided = lock.withLock { chosen }
        if let decided, decided.isEmpty { return }

        let result: Bank? = try? withError { error -> Bank? in
            guard let payload = Self.pack(
                sources, grid: (32, 8, Self.n / 2), threadGroup: (32, 8, 1),
                outputShapes: [[Self.n / 2, 1088]], outputDTypes: [.uint32]
            ).first else { return nil }
            try error.check()
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            try checkedEval(payload)

            var prepared: [Int: MLXFast.MLXFastKernel.Launch] = [:]
            for rows in Self.widths {
                prepared[rows] = Self.tile.prepare(
                    template: [("T", DType.bfloat16), ("TC", rows), ("N_SIZE", Self.n)],
                    grid: (32, 2, Self.n / 4), threadGroup: (32, 2, 1),
                    outputShapes: [[1, rows, Self.n]], outputDTypes: [.bfloat16])
            }
            // The current route (including VerifyTile8 if selected), with this layer not yet registered.
            func reference(_ x: MLXArray, _ rows: Int) -> MLXArray? {
                if let win = referenceWindow?(rows), let y = win.apply(layer, x) {
                    return y
                }
                return Qwen4ExpAffineQMM.tryMatmul(x, layer, tile: true)
            }
            let candidates = decided ?? Set(Self.widths)
            var passed: Set<Int> = []
            var inputsByWidth: [Int: [MLXArray]] = [:]
            for rows in Self.widths where candidates.contains(rows) {
                guard let launch = prepared[rows] else { continue }
                var inputs = [MLXArray]()
                for (i, scale) in [Float(0.5), 4, 0.01].enumerated() {
                    let x = (MLXRandom.normal(
                        [1, rows, Self.k], key: MLXRandom.key(UInt64(0x4744_4E00 + 16 * rows + i)))
                        * scale).asType(.bfloat16)
                    guard let wanted = reference(x, rows),
                        let got = launch([x, payload]).first,
                        got.shape == wanted.shape, got.dtype == wanted.dtype
                    else { break }
                    try error.check()
                    let same = all(got.view(dtype: .uint16) .== wanted.view(dtype: .uint16))
                    try checkedEval(same)
                    guard same.item(Bool.self) else { break }
                    inputs.append(x)
                }
                guard inputs.count == 3 else { continue }
                passed.insert(rows)
                inputsByWidth[rows] = inputs
            }

            // One representative layer decides each width by timing.
            var selected = passed
            if decided == nil {
                selected = []
                for rows in passed.sorted() {
                    guard let launch = prepared[rows], let inputs = inputsByWidth[rows] else {
                        continue
                    }
                    let faster = try Qwen4ExpKernelChoice.preferAlternative(
                        "gdn in-projection rows=\(rows)", outputs: 1
                    ) { packed, i in
                        if packed { return launch([inputs[i], payload]) }
                        guard let ref = reference(inputs[i], rows) else { return [] }
                        return [ref]
                    }
                    try error.check()
                    if faster { selected.insert(rows) }
                }
                lock.withLock {
                    chosen = selected
                    if !selected.isEmpty { launches = prepared }
                }
                FileHandle.standardError.write(
                    Data(
                        "[qwen4-packed-gdn] selected widths \(selected.sorted()), others use the original path\n"
                            .utf8))
            } else if selected.count != decided?.count {
                FileHandle.standardError.write(
                    Data(
                        "[qwen4-packed-gdn] a layer matched bits at widths \(selected.sorted()) only\n"
                            .utf8))
            }
            guard !selected.isEmpty else { return nil }
            return Bank(
                sources: sources, identities: ids, payload: payload, widths: selected)
        }
        if let result {
            lock.withLock { banks[ids[0]] = result }
        }
    }

    private static let pack = MLXFast.metalKernel(
        name: "qwen4_pack_gdn_in_8bit",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: packSource, ensureRowContiguous: true)

    private static let tile = MLXFast.metalKernel(
        name: "qwen4_packed_gdn_in",
        inputNames: ["x", "bank"], outputNames: ["y"],
        source: tileSource, header: aluCopyAffineQMVHeader + aluCopyMultiTokenHeader,
        ensureRowContiguous: true)

    // Grid (lane 32, K block 8, row pair N/2). 1088 words a pair: 1024 of
    // weight bytes, then 64 of (scale, bias) records.
    private static let packSource = """
        const uint lane = thread_position_in_grid.x;
        const uint k = thread_position_in_grid.y;
        const uint pair = thread_position_in_grid.z;
        device uint* base = bank + pair * 1088;
        const device uint* r0 = w + (pair * 2) * 512 + k * 64 + lane * 2;
        const device uint* r1 = r0 + 512;
        ((device uint4*)base)[k * 32 + lane] = uint4(r0[0], r0[1], r1[0], r1[1]);
        if (lane < 8) {
          const uint r = lane & 1;
          const uint g = lane >> 1;
          const uint index = (pair * 2 + r) * 32 + k * 4 + g;
          base[1024 + k * 8 + g * 2 + r] = as_type<uint>(ushort2(
              as_type<ushort>(scales[index]), as_type<ushort>(biases[index])));
        }
        """

    // `aluCopyTileSource` for BITS 8, GS 64, K 2048, two rows per SIMD group,
    // all TC rows in one chunk: lane split, x loads, qdot, simd_sum, cast.
    private static let tileSource = """
        const uint pair = threadgroup_position_in_grid.z * 2 + simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const device uint* base = bank + pair * 1088;
        float result[TC][2];
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int row = 0; row < 2; ++row) result[t][row] = 0.0f;
        }
        for (int k = 0; k < 8; ++k) {
          const uint4 wv = ((const device uint4*)base)[k * 32 + lane];
          const uint2 fv = *((const device uint2*)(base + 1024 + k * 8 + (lane / 8) * 2));
          float xv[TC][8];
          float sums[TC];
          _Pragma("clang loop unroll(full)")
          for (int t = 0; t < TC; ++t) {
            sums[t] = qmv_load_vector<T, 8, 8>(x + t * 2048 + k * 256 + lane * 8, xv[t]);
          }
          _Pragma("clang loop unroll(full)")
          for (int row = 0; row < 2; ++row) {
            const uchar4 a = as_type<uchar4>(row == 0 ? wv.x : wv.z);
            const uchar4 b = as_type<uchar4>(row == 0 ? wv.y : wv.w);
            float wf[8];
            wf[0] = a.x; wf[1] = a.y; wf[2] = a.z; wf[3] = a.w;
            wf[4] = b.x; wf[5] = b.y; wf[6] = b.z; wf[7] = b.w;
            const ushort2 pr = as_type<ushort2>(row == 0 ? fv.x : fv.y);
            const float s = float(as_type<T>(pr.x));
            const float bi = float(as_type<T>(pr.y));
            _Pragma("clang loop unroll(full)")
            for (int t = 0; t < TC; ++t) {
              result[t][row] += qmv_qdot_unpacked<8, 8>(wf, xv[t], s, bi, sums[t]);
            }
          }
        }
        _Pragma("clang loop unroll(full)")
        for (int t = 0; t < TC; ++t) {
          _Pragma("clang loop unroll(full)")
          for (int row = 0; row < 2; ++row) {
            const float r = simd_sum(result[t][row]);
            if (lane == 0) y[t * N_SIZE + pair * 2 + row] = T(r);
          }
        }
        """
}
