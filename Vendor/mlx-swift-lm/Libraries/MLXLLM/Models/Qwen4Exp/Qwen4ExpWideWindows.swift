// Qwen4ExpWideWindows.swift
// Wide GDN deferred step (16 or 32 rows) sharing ty with tv (12/24 KiB TGP)
// and exact anchor editing/bit-comparison helpers.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpWideWindows {
    static let widths = [16, 32]
    static let gdnEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GDN")
    static let headEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_HEAD")

    static func edited(_ text: String, _ edits: [(String, String)]) -> String? {
        var out = text
        for (old, new) in edits {
            guard out.components(separatedBy: old).count == 2 else { return nil }
            out = out.replacingOccurrences(of: old, with: new)
        }
        return out
    }

    static func report(_ what: String, _ result: String) {
        FileHandle.standardError.write(Data("[qwen4-wide-windows] \(what): \(result)\n".utf8))
    }

    static func bitEqual(_ lhs: [MLXArray], _ rhs: [MLXArray]) throws -> Bool {
        guard lhs.count == rhs.count, !lhs.isEmpty else { return false }
        var checks: [MLXArray] = []
        for (a, b) in zip(lhs, rhs) {
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            let bits: DType = a.dtype.size == 2 ? .uint16 : (a.dtype.size == 1 ? .uint8 : .uint32)
            checks.append(all(a.view(dtype: bits) .== b.view(dtype: bits)))
        }
        try checkedEval(checks)
        return checks.allSatisfy { $0.item(Bool.self) }
    }
}

extension Qwen4ExpGDNDeferred {
    static func wideSource(normLoop: Bool) -> String? {
        guard let pair = Qwen4ExpGDNPackedWindow.pairSource() else { return nil }
        var edits: [(String, String)] = [
            ("S == 8", "S >= 8 && S <= 32"),
            ("threadgroup V ty[S * NSG];", "threadgroup V* ty = tv;"),
            (
                """
                if (sg < 3 * uint(S)) {
                  const int s = int(sg / 3);
                  const uint which = sg % 3;
                """,
                """
                for (uint job = sg; job < 3 * uint(S); job += NSG) {
                  const int s = int(job / 3);
                  const uint which = job % 3;
                """
            ),
            (
                "*(device V*)(tape + (sg * HV + hv) * D + 4 * lane) = x;",
                "*(device V*)(tape + (job * HV + hv) * D + 4 * lane) = x;"
            ),
        ]
        if normLoop {
            edits += [
                (
                    """
                    const uint norm_s = sg - (NSG - 1 - S);
                    V w_pre;
                    float gate[4];
                    if (norm_s < uint(S)) {
                      const V z = qwen4_gdn_read4(zg + norm_s * zg_strides[1] + hv * zg_strides[2]
                          + 4 * lane * zg_strides[3], zg_strides[3]);
                      w_pre = qwen4_gdn_read4(nw + 4 * lane * nw_strides[0], nw_strides[0]);
                      for (int i = 0; i < 4; ++i) {
                        gate[i] = Qwen4StepSigmoid()(static_cast<float>(z[i]));
                      }
                    }

                    """, ""
                ),
                (
                    """
                    if (norm_s < uint(S)) {
                      const V vals
                    """,
                    """
                    for (uint norm_s = sg; norm_s < uint(S); norm_s += NSG) {
                      V w_pre;
                      float gate[4];
                      {
                        const V z = qwen4_gdn_read4(zg + norm_s * zg_strides[1] + hv * zg_strides[2]
                            + 4 * lane * zg_strides[3], zg_strides[3]);
                        w_pre = qwen4_gdn_read4(nw + 4 * lane * nw_strides[0], nw_strides[0]);
                        for (int i = 0; i < 4; ++i) {
                          gate[i] = Qwen4StepSigmoid()(static_cast<float>(z[i]));
                        }
                      }
                    {
                      const V vals
                    """
                ),
            ]
        }
        guard let out = Qwen4ExpWideWindows.edited(pair, edits) else { return nil }
        return normLoop ? out + "\n}\n" : out
    }

    private static let wideKernels: [Int: MLXFast.MLXFastKernel] = {
        var out: [Int: MLXFast.MLXFastKernel] = [:]
        for rows in Qwen4ExpWideWindows.widths {
            guard let source = wideSource(normLoop: rows > 31) else { continue }
            out[rows] = MLXFast.metalKernel(
                name: "qwen4_gdn_window_step_deferred_wide\(rows)",
                inputNames: [
                    "qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs",
                    "nw", "eps",
                ],
                outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb", "y_sums"],
                source: source, header: Qwen4ExpGDNPackedWindow.header,
                ensureRowContiguous: false)
        }
        return out
    }()

    private static let wideLock = NSLock()
    nonisolated(unsafe) private static var wideLaunches: [Int: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var wideRows: Set<Int> = []
    static var wideVerifiedRows: Set<Int> { wideLock.withLock { wideRows } }
    static func supports(positions: Int) -> Bool {
        positions <= 16 || wideVerifiedRows.contains(positions)
    }

    private static func wideLaunch(rows: Int, hk: Int, hv: Int, channels: Int, rps: Int)
        -> MLXFast.MLXFastKernel.Launch?
    {
        guard let kernel = wideKernels[rows] else { return nil }
        return wideLock.withLock {
            if let cached = wideLaunches[rows] { return cached }
            let built = kernel.prepare(
                template: [
                    ("T", MLX.DType.bfloat16), ("HK", hk), ("HV", hv),
                    ("C", channels), ("S", rows), ("RPS", rps),
                ],
                grid: (1024, 1, hv), threadGroup: (1024, 1, 1),
                outputShapes: [
                    [1, rows, hv, 128], [1, rows, 3, channels], [1, hv, 128, 128],
                    [1, rows, 3, hv, 128], [1, rows, hv, 2], [rows * hv * 16],
                ],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .float32])
            wideLaunches[rows] = built
            return built
        }
    }

    static func wideStep(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray, checking: Bool = false
    ) -> (step: Step, normedSums: MLXArray)? {
        let rows = qkv.ndim == 3 ? qkv.dim(1) : 0
        let hk = gdn.numKHeads
        let hv = gdn.numVHeads
        let channels = gdn.convDim
        let rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        let qScale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        guard Qwen4ExpWideWindows.widths.contains(rows),
            checking || wideVerifiedRows.contains(rows),
            Qwen4ExpGDNPackedWindow.covers(hk: hk, hv: hv, rps: rps),
            qkv.shape == [1, rows, channels],
            convState.shape == [1, 3, channels], convState.dtype == .bfloat16,
            ssm.shape == [1, hv, 128, 128], ssm.dtype == .float32,
            z.ndim == 4, z.dim(1) == rows, a.ndim == 3, a.dim(1) == rows,
            b.ndim == 3, b.dim(1) == rows,
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv[0..., 0 ..< 8], z: z[0..., 0 ..< 8], a: a[0..., 0 ..< 8],
                b: b[0..., 0 ..< 8], convWeight: gdn.conv1d.weight, aLog: gdn.aLog,
                dtBias: gdn.dtBias, qScale: qScale, normWeight: gdn.norm.weight,
                keyHeads: hk, valueHeads: hv),
            let launch = wideLaunch(rows: rows, hk: hk, hv: hv, channels: channels, rps: rps)
        else { return nil }
        let o = launch([
            qkv, z, a, b, convState, gdn.conv1d.weight, ssm, gdn.aLog, gdn.dtBias,
            qScale.reshaped([1]), gdn.norm.weight,
            ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps),
        ])
        guard o.count == 6 else { return nil }
        return (
            Step(normed: o[0], convStack: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4]),
            o[5]
        )
    }

    static func prepareWide(_ gdn: Qwen35GatedDeltaNet, vectorState: Bool) {
        wideLock.withLock { wideRows = [] }
        guard Qwen4ExpWideWindows.gdnEnabled, verified, vectorState else { return }
        let hk = gdn.numKHeads
        let hv = gdn.numVHeads
        let channels = gdn.convDim
        let qScale = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        var passed: Set<Int> = []
        for rows in Qwen4ExpWideWindows.widths {
            let ok = (try? withError { error -> Bool in
                for (i, scale) in [(Float(1), Float(0.1)), (4, 1), (0.05, 0)].enumerated() {
                    func rnd(_ shape: [Int], _ k: Int, _ factor: Float) -> MLXArray {
                        MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0x5744_0000 + rows * 64 + i * 8 + k)))
                            * factor
                    }
                    let end = channels + hv * 128
                    let projection = rnd([1, rows, end + 2 * hv], 1, scale.0).asType(.bfloat16)
                    let conv = rnd([1, 3, channels], 2, scale.0).asType(.bfloat16)
                    let state = rnd([1, hv, 128, 128], 3, scale.1).asType(.float32)
                    try checkedEval([projection, conv, state])
                    let qkv = projection[0..., 0..., 0 ..< channels]
                    let z = projection[0..., 0..., channels ..< end].reshaped(1, rows, hv, 128)
                    let b = projection[0..., 0..., end ..< (end + hv)]
                    let a = projection[0..., 0..., (end + hv) ..< (end + 2 * hv)]
                    guard let wide = wideStep(
                        gdn, qkv: qkv, z: z, a: a, b: b, convState: conv, ssm: state, checking: true)
                    else { return false }
                    var chained: [Step] = []
                    var starts: [MLXArray] = []
                    var c = conv
                    var s = state
                    for w in 0 ..< rows / 4 {
                        let r = (4 * w) ..< (4 * w + 4)
                        guard let one = step(
                            qkv: qkv[0..., r], z: z[0..., r], a: a[0..., r], b: b[0..., r],
                            convState: c, convWeight: gdn.conv1d.weight, ssm: s,
                            aLog: gdn.aLog, dtBias: gdn.dtBias, qScale: qScale,
                            normWeight: gdn.norm.weight, eps: gdn.norm.eps,
                            keyHeads: hk, valueHeads: hv, vec: true)
                        else { return false }
                        starts.append(s)
                        chained.append(one)
                        c = one.convStack.reshaped(4, 3, channels)[3 ..< 4]
                        s = one.stateFinal
                    }
                    try error.check()
                    var expected: [MLXArray] = [
                        concatenated(chained.map(\.normed), axis: 1),
                        concatenated(chained.map(\.convStack), axis: 1),
                        s,
                        concatenated(chained.map(\.tape), axis: 1),
                        concatenated(chained.map(\.tapeGB), axis: 1),
                    ]
                    var actual: [MLXArray] = [
                        wide.step.normed, wide.step.convStack, wide.step.stateFinal,
                        wide.step.tape, wide.step.tapeGB,
                    ]
                    var sums: [MLXArray] = []
                    for h in 0 ..< rows / 8 {
                        guard let ref = Qwen4ExpVerifyTile8.referenceLaneSums(
                            wide.step.normed[0..., (8 * h) ..< (8 * h + 8)].reshaped(1, 8, -1))
                        else { return false }
                        sums.append(ref)
                    }
                    expected.append(concatenated(sums, axis: 0))
                    actual.append(wide.normedSums)
                    for keep in [1, 3, 4, 5, 8, 11, rows - 4, rows - 1] {
                        let w = keep / 4
                        expected.append(
                            keep % 4 == 0
                                ? starts[w]
                                : fold(base: starts[w], tape: chained[w].tape,
                                       tapeGB: chained[w].tapeGB, keep: keep % 4, valueHeads: hv))
                        actual.append(
                            fold(base: state, tape: wide.step.tape, tapeGB: wide.step.tapeGB,
                                 keep: keep, valueHeads: hv))
                    }
                    guard try Qwen4ExpWideWindows.bitEqual(expected, actual) else { return false }
                }
                return true
            }) ?? false
            if ok { passed.insert(rows) }
            Qwen4ExpWideWindows.report(
                "gdn deferred wide \(rows)", ok ? "bit-exact, used" : "MISMATCH, off")
        }
        wideLock.withLock { wideRows = passed }
    }
}
