// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The hyper-connection up-mix (`qwen4_hc_upmix` and its act / grouped forms)
/// with the four stream gates evaluated side by side.
///
/// A SIMD group ends with one value per stream, and lane 0 took the four
/// sigmoids in turn while the other lanes waited. Here lane s takes stream s:
/// its sigmoid, its product with the stream value it alone reads, and lane 0
/// then adds the four in the same order. The 8-bit rows load four weights at
/// a time. Same operations, same order: the same bits.
///
/// Compared with the stock kernels at load on this checkpoint's up bank, for
/// one to four tokens; a differing value or a failed launch keeps the stock
/// kernels. Kill: `DARKBLOOM_QWEN4_HC_UPMIX_LANES=0`.
enum Qwen4ExpHCUpmixLanes {
    static let enabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_HC_UPMIX_LANES"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }()
    private static let check = Qwen4ExpPromptLaunchCheck()
    static var verified: Bool { check.enabled }

    private static func replacing(_ text: String, _ old: String, _ new: String) -> String? {
        text.components(separatedBy: old).count == 2
            ? text.replacingOccurrences(of: old, with: new) : nil
    }

    private static let header: String? = replacing(
        upmixHeader, "for (int i = 0; i < N; ++i) accum += xt[i] * w[i];",
        """
        for (int i = 0; i < N; i += 4) {
                    const uchar4 b = as_type<uchar4>(*(const device uint*)(w + i));
                    for (int j = 0; j < 4; ++j) accum += xt[i + j] * b[j];
                }
        """)

    private static func source(_ stock: String) -> String? {
        let streams = """
                T stream_pre[4];
                for (int s = 0; s < 4; ++s) {
                    stream_pre[s] = normed[size_t(tok) * ROWS_OUT + column + s * H];
                }
                """
        let own = "const T stream_own = normed[size_t(tok) * ROWS_OUT + column + int(lane & 3u) * H];"
        guard let loaded = replacing(stock, streams, own),
            let end = loaded.range(of: "T up[4];"),
            loaded.components(separatedBy: "T up[4];").count == 2
        else { return nil }
        return loaded[..<end.lowerBound] + """
                T up[4];
                for (int s = 0; s < 4; ++s) {
                    up[s] = T(simd_sum(result[s]));
                }
                const uint own = lane & 3u;
                T gate = hcu_sigmoid(own == 0u ? up[0] : own == 1u ? up[1] : own == 2u ? up[2] : up[3]);
                T product = gate * stream_own;
                T lifted = product + T(0);
                const float l0 = simd_broadcast(float(lifted), 0);
                const float l1 = simd_broadcast(float(lifted), 1);
                const float l2 = simd_broadcast(float(lifted), 2);
                const float l3 = simd_broadcast(float(lifted), 3);
                if (lane == 0) {
                    T total = T(l0);
                    total = T(l1) + total;
                    total = T(l2) + total;
                    total = T(l3) + total;
                    T mean = total * T(0.25f);
                    mixed[size_t(tok) * H + column] = mean;
                }
                """
    }

    private static func make(act: Bool, grouped: Bool) -> MLXFast.MLXFastKernel? {
        guard enabled, let header, let stock = act ? qwen4HCUpmixActSource : upmixSource,
            let source = source(stock)
        else { return nil }
        let text =
            grouped
            ? Qwen4ExpHCHybrid.groupedSource(
                source, token: "const uint tok = threadgroup_position_in_grid.z;",
                simdgroup: "const uint sg = simdgroup_index_in_threadgroup;") : source
        return MLXFast.metalKernel(
            name: "qwen4_hc_upmix_lanes\(act ? "_act" : "")\(grouped ? "_tg" : "")",
            inputNames: ["combined", "w", "scales", "biases", "normed"] + (act ? ["act"] : []),
            outputNames: ["mixed", "injection"], source: text, header: header,
            ensureRowContiguous: true)
    }

    private static let plain = make(act: false, grouped: false)
    private static let plainGrouped = make(act: false, grouped: true)
    private static let act = make(act: true, grouped: false)
    private static let actGrouped = make(act: true, grouped: true)

    static func kernel(act wantsAct: Bool, grouped: Bool) -> MLXFast.MLXFastKernel? {
        wantsAct ? (grouped ? actGrouped : act) : (grouped ? plainGrouped : plain)
    }

    static func preCheck(_ up: Linear, hidden: Int, hcCount: Int) {
        check.qualify("qwen4-hc-upmix-lanes") { fault in
            guard enabled, hcCount == 4, let q = up as? QuantizedLinear,
                ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
                q.bias == nil, q.mode == .affine, q.bits == 8, let biases = q.biases,
                q.scales.dtype == .bfloat16, biases.dtype == .bfloat16, q.weight.dtype == .uint32,
                q.weight.dim(0) == hcCount * hidden
            else { return false }
            let rows = q.weight.dim(1) * 4
            let packs = Qwen4ExpAffineQMV.packsPerThread(
                inputDim: rows, outputDim: hcCount * hidden, bits: q.bits)
            for tokens in 1 ... 4 {
                func random(_ width: Int, _ seed: Int, _ scale: Float) -> MLXArray {
                    (MLXRandom.normal([1, tokens, width], key: MLXRandom.key(UInt64(seed + tokens)))
                        * scale).asType(.bfloat16)
                }
                let combined = random(rows + hcCount, 500, Float(tokens) * 2)
                let normed = random(hcCount * hidden, 600, 1)
                let activated = random(rows, 700, Float(tokens))
                for act in [false, true] {
                    for grouped in [false, true] {
                        guard let stock = Qwen4ExpHCFused.stockUpmixKernel(act: act, grouped: grouped),
                            let lanes = kernel(act: act, grouped: grouped)
                        else { return false }
                        func launch(_ kernel: MLXFast.MLXFastKernel) -> [MLXArray] {
                            kernel(
                                [combined, q.weight, q.scales, biases, normed]
                                    + (act ? [activated] : []),
                                template: [
                                    ("T", DType.bfloat16), ("BITS", q.bits), ("GS", q.groupSize),
                                    ("K_SIZE", rows), ("H", hidden), ("PACKS_PER_THREAD", packs),
                                ],
                                grid: grouped
                                    ? (32, 2 * tokens * (hidden / 2 + 1), 1)
                                    : (32, 2 * (hidden / 2 + 1), tokens),
                                threadGroup: grouped ? (32, 2 * tokens, 1) : (32, 2, 1),
                                outputShapes: [[1, tokens, hidden], [1, tokens, hcCount]],
                                outputDTypes: [.bfloat16, .bfloat16])
                        }
                        try fault.check()
                        let original = launch(stock)
                        try fault.check()
                        let candidate = launch(lanes)
                        try fault.check()
                        guard original.count == 2, candidate.count == 2,
                            original[0].shape == [1, tokens, hidden],
                            original[1].shape == [1, tokens, hcCount]
                        else { return false }
                        try checkedEval(original, candidate)
                        for (a, b) in zip(original, candidate) {
                            guard a.shape == b.shape, a.dtype == .bfloat16, b.dtype == a.dtype
                            else { return false }
                            let same = arrayEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                            try fault.check()
                            try checkedEval(same)
                            guard same.item(Bool.self) else { return false }
                        }
                    }
                }
            }
            return true
        }
    }
}
