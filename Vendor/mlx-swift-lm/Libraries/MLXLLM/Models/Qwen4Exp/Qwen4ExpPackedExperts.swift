// Copyright © 2026 Eigen Labs / Darkbloom.
//
// Packed copy of the routed gate/up expert bank for decode verify windows of
// 2 to 4 rows, built at model load (value-exact: the same bytes, scales and
// biases rearranged; nothing re-quantized). For every group of four
// neighboring rows and each 512-value step, one lane's two weight words of
// all four rows are two aligned uint4 loads and the step's scales and biases
// of the four rows one more, instead of eight 4-byte loads and sixteen
// 2-byte loads from three arrays. The arithmetic is the front kernel's
// (`stock_load_vector`, `qmv_qdot`'s 4-bit nibble sums, `simd_sum`, casts,
// router fold, slot order). Same bytes: 4,608 B a quad, as the original rows.
// The prompt keeps the original banks. Each layer is checked bit for bit
// against `tryMoEFrontRouted` at widths 2...4; one layer per width is timed
// and a width is used only if it is at least 2% faster, else the copies are
// freed. Kill: DARKBLOOM_QWEN4_PACKED_EXPERTS=0.

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Qwen4ExpPackedExperts: @unchecked Sendable {
    static let shared = Qwen4ExpPackedExperts()
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_PACKED_EXPERTS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "false", "off", "no"].contains(raw ?? "") { return false }
        if ["1", "true", "on", "yes"].contains(raw ?? "") { return true }
        // ~12.1 GiB packed expert copy: enable on >= 48 GiB hosts (128 GB CI), skip on 36 GB Studio.
        return ProcessInfo.processInfo.physicalMemory >= 48 * 1024 * 1024 * 1024
    }()

    private struct Entry {
        let sources: [MLXArray]
        let identities: [UInt]
        let payload: MLXArray
        var launches: [Int: MLXFast.MLXFastKernel.Launch]
    }
    private let lock = NSLock()
    private var entries: [ObjectIdentifier: Entry] = [:]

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

    typealias Bank = (weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int)

    /// The window's front through the packed bank, or nil (original kernel).
    static func front(
        switchMLP: SwitchGLU, x: MLXArray, gate: Bank, up: Bank, gateLogit: Bank,
        routedGateUp: Bank, routerLogits: MLXArray, rowsAdjacent: Bool
    ) -> (swiglu: MLXArray, gateLogit: MLXArray, routed: MLXArray, ids: MLXArray, scores: MLXArray)? {
        guard enabled, x.ndim == 3, x.dim(0) == 1, (2 ... 4).contains(x.dim(1)),
            x.dtype == .bfloat16, rowsAdjacent
        else { return nil }
        let rows = x.dim(1)
        let entry = shared.lock.withLock { shared.entries[ObjectIdentifier(switchMLP)] }
        guard let entry, let launch = entry.launches[rows],
            identities([routedGateUp.weight, routedGateUp.scales, routedGateUp.biases])
                == entry.identities
        else { return nil }
        let r = launch([
            x, gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases,
            gateLogit.weight, gateLogit.scales, gateLogit.biases, entry.payload,
            routerLogits.reshaped(rows, 256),
        ])
        guard r.count == 5 else { return nil }
        return (r[0], r[1], r[2], r[3], r[4])
    }

    private static let pack = MLXFast.metalKernel(
        name: "qwen4_pack_routed_gate_up",
        inputNames: ["w", "scales", "biases"], outputNames: ["bank"],
        source: """
            // grid (128: lane + 32 k, 256 quads, experts)
            const uint lane = thread_position_in_grid.x % 32;
            const uint k = thread_position_in_grid.x / 32;
            const uint quad = thread_position_in_grid.y;
            const uint e = thread_position_in_grid.z;
            device uint* base = bank + (size_t(e) * 256 + quad) * 1152 + k * 288;
            uint4 a;
            uint4 b;
            for (int r = 0; r < 4; ++r) {
              const size_t row = size_t(e) * 1024 + quad * 4 + r;
              a[r] = w[row * 256 + k * 64 + lane * 2];
              b[r] = w[row * 256 + k * 64 + lane * 2 + 1];
            }
            ((device uint4*)base)[lane] = a;
            ((device uint4*)(base + 128))[lane] = b;
            {
              const uint g = lane / 4;
              const uint r = lane % 4;
              const size_t row = size_t(e) * 1024 + quad * 4 + r;
              base[256 + lane] = as_type<uint>(ushort2(
                  as_type<ushort>(scales[row * 32 + k * 8 + g]),
                  as_type<ushort>(biases[row * 32 + k * 8 + g])));
            }
            """,
        ensureRowContiguous: true)

    private static let packedHeader = """
        template <typename T>
        inline float pk_qdot(uint w0, uint w1, const thread float* xt, float scale, float bias,
                             float sum) {
          float accum = 0.0f;
          for (int i = 0; i < 4; ++i) {
            const uint word = i < 2 ? w0 : w1;
            const uint16_t v = uint16_t((word >> ((i & 1) * 16)) & 0xffffu);
            accum +=
                (xt[4 * i] * (v & 0x000f)
                 + xt[4 * i + 1] * (v & 0x00f0)
                 + xt[4 * i + 2] * (v & 0x0f00)
                 + xt[4 * i + 3] * (v & 0xf000));
          }
          return scale * accum + sum * bias;
        }

        template <typename T, int K>
        inline void pk_qmv_rows(const device T* x_row, const device uint* quad, uint lane,
                                thread float* result) {
          const device T* xp = x_row + int(lane) * 16;
          float xv[16];
          for (int k = 0; k < K / 512; ++k) {
            const device uint* base = quad + k * 288;
            float sum = stock_load_vector<T, 16, 4>(xp, xv);
            const uint4 a = ((const device uint4*)base)[lane];
            const uint4 b = ((const device uint4*)(base + 128))[lane];
            const uint4 f = ((const device uint4*)(base + 256))[lane / 4];
            for (int row = 0; row < 4; ++row) {
              const float s = float(as_type<T>(ushort(f[row] & 0xffffu)));
              const float bi = float(as_type<T>(ushort(f[row] >> 16)));
              result[row] += pk_qdot<T>(a[row], b[row], xv, s, bi, sum);
            }
            xp += 512;
          }
        }
        """

    /// The routed-rows front source with the routed gate/up reading the packed bank.
    private static let kernel: MLXFast.MLXFastKernel? = {
        var t = pk_qwen4MoEFrontSourceTemplate.replacingOccurrences(
            of: "/*EXPERT*/", with: pk_qwen4FrontRouteSource)
        guard let start = t.range(of: "      constexpr int PF_R = qmv_pack_factor<BITS_R>();"),
            let paired = t.range(of: "      if (PAIRED) {", range: start.upperBound ..< t.endIndex),
            let tail = t.range(
                of: "      float gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};", range: paired.upperBound ..< t.endIndex)
        else { return nil }
        t.replaceSubrange(
            start.lowerBound ..< tail.lowerBound,
            with: "      const device uint* qb = pk + size_t(expert) * 294912;\n")
        let gateCall = """
                    stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
                        x_row, we, se, be, out_row, lane, gate);
            """
        let upCall = """
                    stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(
                        x_row, (const device uint32_t*)((const device uint8_t*)we + size_t(I_SIZE) * row_w),
                        se + size_t(I_SIZE) * row_g, be + size_t(I_SIZE) * row_g, out_row, lane, up);
            """
        // Match the copied text's own indentation.
        guard let g = t.range(of: "        stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(\n            x_row, we, se, be, out_row, lane, gate);"),
            let u = t.range(of: "        stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(\n            x_row, (const device uint32_t*)((const device uint8_t*)we + size_t(I_SIZE) * row_w),\n            se + size_t(I_SIZE) * row_g, be + size_t(I_SIZE) * row_g, out_row, lane, up);")
        else { return nil }
        _ = (gateCall, upCall)
        t.replaceSubrange(u, with: "        pk_qmv_rows<T, K_SIZE>(x_row, qb + size_t(128 + out_row / 4) * 1152, lane, up);")
        guard let g2 = t.range(of: "        stock_qmv_fast_rows<T, BITS_R, GS_R, K_SIZE, I_SIZE>(\n            x_row, we, se, be, out_row, lane, gate);") else { return nil }
        _ = g
        t.replaceSubrange(g2, with: "        pk_qmv_rows<T, K_SIZE>(x_row, qb + size_t(out_row / 4) * 1152, lane, gate);")
        // Rows adjacent: tile on grid z, row on grid y.
        let tileRead = "uint n_tile = threadgroup_position_in_grid.y;"
        let rowRead = "uint b_idx = threadgroup_position_in_grid.z;"
        guard t.components(separatedBy: tileRead).count == 2,
            t.components(separatedBy: rowRead).count == 2
        else { return nil }
        t = t.replacingOccurrences(of: tileRead, with: "uint n_tile = threadgroup_position_in_grid.z;")
            .replacingOccurrences(of: rowRead, with: "uint b_idx = threadgroup_position_in_grid.y;")
        return MLXFast.metalKernel(
            name: "qwen4_moe_front_routed_rows_packed",
            inputNames: [
                "x", "w_g", "s_g", "b_g", "w_u", "s_u", "b_u", "w_l", "s_l", "b_l", "pk", "logits",
            ],
            outputNames: ["y", "yl", "yr", "ids_out", "scores_out"],
            source: t,
            header: pk_qwen4AffineQMVHeader + pk_qwen4SharedFrontHeader + pk_qwen4StockQMVHeader
                + packedHeader,
            ensureRowContiguous: true)
    }()

    private static func earlyRanks() -> Bool {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MOE_FRONT_EARLY_RANKS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    private static func launch(
        rows: Int, gate: Bank, gateLogit: Bank
    ) -> MLXFast.MLXFastKernel.Launch? {
        guard let kernel else { return nil }
        let sharedN = gate.weight.dim(0)
        let logitN = gateLogit.weight.dim(0)
        let sharedTiles = (sharedN + 3) / 4
        let routedTiles = 512 / 4
        return kernel.prepare(
            template: [
                ("T", DType.bfloat16), ("BITS", gate.bits), ("GS", gate.groupSize),
                ("K_SIZE", 2048), ("N_SIZE", sharedN),
                ("PACKS_PER_THREAD", Qwen4ExpAffineQMV.packsPerThread(
                    inputDim: 2048, outputDim: sharedN, bits: gate.bits)),
                ("BITS2", gateLogit.bits), ("GS2", gateLogit.groupSize), ("N2_SIZE", logitN),
                ("PACKS_PER_THREAD2", Qwen4ExpAffineQMV.packsPerThread(
                    inputDim: 2048, outputDim: logitN, bits: gateLogit.bits)),
                ("N_TILES", sharedTiles), ("SPLIT", true), ("PAIRED", false),
                ("BITS_R", 4), ("GS_R", 64), ("I_SIZE", 512), ("R_TILES", routedTiles),
                ("TOPK", 8), ("EARLY_RANKS", earlyRanks()),
            ],
            grid: (32, 2 * rows, sharedTiles + 1 + 8 * routedTiles),
            threadGroup: (32, 2, 1),
            outputShapes: [[1, rows, sharedN], [1, rows, logitN], [rows * 8, 512], [rows, 8], [rows, 8]],
            outputDTypes: [.bfloat16, .bfloat16, .bfloat16, .uint32, .bfloat16])
    }

    /// Builds, checks and times the copies for `blocks`; frees what is not used.
    func prepare(blocks: [Qwen35SparseMoeBlock]) {
        lock.withLock { entries = [:] }
        guard Self.enabled, Device.defaultDevice().deviceType == .gpu, Self.kernel != nil,
            Qwen4ExpAffineQMV.frontSplitOverride ?? Qwen4ExpAffineQMV.frontSplitEnabled,
            !(Qwen4ExpAffineQMV.frontPairedOverride ?? Qwen4ExpAffineQMV.frontPairedEnabled)
        else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        var built: [ObjectIdentifier: Entry] = [:]
        var failed = 0
        var timedBlock: Qwen35SparseMoeBlock?
        let ok: Bool? = try? withError { _ -> Bool in
            for block in blocks {
                guard
                    let banks = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([2, 8], dtype: .uint32)),
                    banks.gateUp.bits == 4, banks.gateUp.groupSize == 64,
                    banks.gateUp.weight.shape == [256, 1024, 256],
                    banks.gateUp.scales.shape == [256, 1024, 32],
                    let g = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.gateProj, rows: 2),
                    let u = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.upProj, rows: 2),
                    let l = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpertGate, rows: 2),
                    let ids = Self.identities(
                        [banks.gateUp.weight, banks.gateUp.scales, banks.gateUp.biases]),
                    ids.count == 3
                else { failed += 1; continue }
                let payload = Self.pack(
                    [banks.gateUp.weight, banks.gateUp.scales, banks.gateUp.biases],
                    grid: (128, 256, 256), threadGroup: (128, 1, 1),
                    outputShapes: [[256 * 256 * 1152]], outputDTypes: [.uint32])[0]
                try checkedEval(payload)
                var launches: [Int: MLXFast.MLXFastKernel.Launch] = [:]
                var good = true
                for rows in 2 ... 4 {
                    guard let launch = Self.launch(rows: rows, gate: g, gateLogit: l) else {
                        good = false; break
                    }
                    for (i, scale) in [Float(1), 4, 0.05].enumerated() {
                        let key = MLXRandom.key(UInt64(0x5045_5800 + rows * 16 + i))
                        let x = (MLXRandom.normal([1, rows, 2048], key: key) * scale)
                            .asType(.bfloat16)
                        let logits = (MLXRandom.normal(
                            [rows, 256], key: MLXRandom.key(UInt64(0x5045_5900 + rows * 16 + i)))
                            * 3).asType(.bfloat16)
                        guard
                            let want = Qwen4ExpAffineQMV.tryMoEFrontRouted(
                                x: x, gate: g, up: u, gateLogit: l, routedGateUp: banks.gateUp,
                                routerLogits: logits, rowsAdjacent: true)
                        else { good = false; break }
                        let got = launch([
                            x, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases,
                            l.weight, l.scales, l.biases, payload, logits,
                        ])
                        let wants = [want.swiglu, want.gateLogit, want.routed, want.ids, want.scores]
                        guard got.count == 5 else { good = false; break }
                        try checkedEval(got + wants)
                        for (a, b) in zip(got, wants) {
                            let sameShape = a.shape == b.shape && a.dtype == b.dtype
                            let same = sameShape
                                && arrayEqual(
                                    a.view(dtype: a.dtype == .uint32 ? .uint32 : .uint16),
                                    b.view(dtype: b.dtype == .uint32 ? .uint32 : .uint16)
                                ).item(Bool.self)
                            if !same { good = false }
                        }
                        if !good { break }
                    }
                    if !good { break }
                    launches[rows] = launch
                }
                if good, launches.count == 3 {
                    built[ObjectIdentifier(block.switchMLP)] = Entry(
                        sources: [banks.gateUp.weight, banks.gateUp.scales, banks.gateUp.biases],
                        identities: ids, payload: payload, launches: launches)
                    if timedBlock == nil { timedBlock = block }
                } else {
                    failed += 1
                }
            }
            return true
        }
        guard ok == true, !built.isEmpty, let block = timedBlock else {
            FileHandle.standardError.write(
                Data("[qwen4-packed-experts] not built (\(failed) layers failed), original path\n".utf8))
            return
        }
        // Timing on one layer per width: routes differ a call so experts come from memory.
        var chosen = Set<Int>()
        var report = [String]()
        _ = try? withError { _ -> Bool in
            let key0 = ObjectIdentifier(block.switchMLP)
            guard let entry = built[key0],
                let banks = block.switchMLP.qwen4DecodeBanks(MLXArray.zeros([2, 8], dtype: .uint32)),
                let g = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.gateProj, rows: 2),
                let u = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpert.upProj, rows: 2),
                let l = Qwen4ExpMoEDecodeFolds.qmvPacking(block.sharedExpertGate, rows: 2)
            else { return false }
            for rows in 2 ... 4 {
                let calls = 16
                var xs = [MLXArray](), ls = [MLXArray]()
                for i in 0 ..< calls {
                    xs.append(
                        MLXRandom.normal([1, rows, 2048], key: MLXRandom.key(UInt64(0x7100 + i)))
                            .asType(.bfloat16))
                    ls.append(
                        (MLXRandom.normal([rows, 256], key: MLXRandom.key(UInt64(0x7200 + 32 * rows + i)))
                            * 3).asType(.bfloat16))
                }
                try checkedEval(xs + ls)
                func run(_ packed: Bool) throws -> Double {
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    var outs = [MLXArray]()
                    for i in 0 ..< calls {
                        if packed {
                            outs += entry.launches[rows]!([
                                xs[i], g.weight, g.scales, g.biases, u.weight, u.scales, u.biases,
                                l.weight, l.scales, l.biases, entry.payload, ls[i],
                            ])
                        } else if let r = Qwen4ExpAffineQMV.tryMoEFrontRouted(
                            x: xs[i], gate: g, up: u, gateLogit: l, routedGateUp: banks.gateUp,
                            routerLogits: ls[i], rowsAdjacent: true)
                        {
                            outs += [r.swiglu, r.gateLogit, r.routed, r.ids, r.scores]
                        }
                    }
                    try checkedEval(outs)
                    return Double(DispatchTime.now().uptimeNanoseconds - t0)
                }
                _ = try run(true); _ = try run(false)
                var ratios = [Double]()
                for trial in 0 ..< 6 {
                    let packedFirst = trial % 2 == 1
                    let a = try run(packedFirst)
                    let b = try run(!packedFirst)
                    ratios.append(packedFirst ? a / b : b / a)
                }
                let ratio = ratios.sorted()[3]
                if ratio < 0.98 { chosen.insert(rows) }
                report.append("rows=\(rows) \(String(format: "%.4f", ratio))")
            }
            return true
        }
        var kept = built
        if chosen.isEmpty {
            kept = [:]
        } else {
            for key in kept.keys {
                kept[key]!.launches = kept[key]!.launches.filter { chosen.contains($0.key) }
            }
        }
        lock.withLock { entries = kept }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        FileHandle.standardError.write(
            Data(
                ("[qwen4-packed-experts] layers \(built.count) (\(failed) failed checks); upper-median relative time "
                    + report.joined(separator: ", ") + "; widths \(chosen.sorted())"
                    + (chosen.isEmpty ? " (copies freed)" : "")
                    + String(format: "; %.0f ms\n", ms)).utf8))
    }
}

extension Qwen4ExpTextModel {
    func preparePackedExperts() {
        Qwen4ExpPackedExperts.shared.prepare(blocks: model.layers.map { $0.mlp })
    }
}
