// Copyright © 2026 Eigen Labs.
//
// One verify window of 16 or 32 rows through the paired launches' kernels
// widened to all rows: one GDN deferred step launch a layer where the rows
// would take two or four pair launches, and one head screening pass over the
// lm_head bank where they would take two or four. Each width is kept only if
// it matches the narrower launches bit for bit at load. Nothing here decides
// the window width; the caller does.
// Kill switches: `DARKBLOOM_QWEN4_WIDE_GDN=0`, `DARKBLOOM_QWEN4_WIDE_HEAD=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpWideWindows {
    static let widths = [16, 32]
    static let gdnEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GDN")
    static let headEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_HEAD")

    /// `text` with each `old` replaced by `new`; nil unless each `old` occurs once.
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

// MARK: GDN deferred step over 16 or 32 rows

extension Qwen4ExpGDNDeferred {
    /// The pair launch's text for S rows: the 3*S conv/q/k/v producers loop
    /// over the 32 SIMD groups, `ty` shares `tv` (each SIMD group reads its own
    /// `tv` slot of step s before it writes its own `ty` slot), and past 31
    /// rows the norm rows loop over the SIMD groups too.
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
        // The norm block ends the kernel: close the loop.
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
    /// Window widths (16, 32) whose one-launch step matched at load.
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

    /// One 16- or 32-row window in one launch: the window's `Step` (the state
    /// after its last row, the tape of all rows) and the pair launch's 8-element
    /// lane sums for every row (`[S * HV * 16]`). nil where the width was not
    /// verified at load; `checking` skips that gate (the load check itself).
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
            // `eligible` caps rows at 16; its other checks do not depend on rows.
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

    /// Each width, bit for bit, against S/4 chained four-row `step` launches on
    /// this model's own parameters at three input and state scales: the outputs,
    /// conv stack, final state, tape, the lane sums (per eight rows, as
    /// `pairSelfCheck`) and strict-prefix folds from the tape.
    static func prepareWide(_ gdn: Qwen35GatedDeltaNet, vectorState: Bool) {
        wideLock.withLock { wideRows = [] }
        // The wide launch serves only vector-state layers (`qwen4DeferredVerify`'s `vec`).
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
                        let key: MLXArray = MLXRandom.key(UInt64(0x5744_0000 + rows * 64 + i * 8 + k))
                        let noise: MLXArray = MLXRandom.normal(shape, key: key)
                        return noise * factor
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
                    guard
                        let wide = wideStep(
                            gdn, qkv: qkv, z: z, a: a, b: b, convState: conv, ssm: state,
                            checking: true)
                    else { return false }
                    var chained: [Step] = []
                    var starts: [MLXArray] = []
                    var c = conv
                    var s = state
                    for w in 0 ..< rows / 4 {
                        let r = (4 * w) ..< (4 * w + 4)
                        guard
                            let one = step(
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
                        guard
                            let ref = Qwen4ExpVerifyTile8.referenceLaneSums(
                                wide.step.normed[0..., (8 * h) ..< (8 * h + 8)].reshaped(1, 8, -1))
                        else { return false }
                        sums.append(ref)
                    }
                    expected.append(concatenated(sums, axis: 0))
                    actual.append(wide.normedSums)
                    // A strict accepted prefix folds from the window's base over its tape.
                    for keep in [1, 3, 4, 5, 8, 11, rows - 4, rows - 1] {
                        let w = keep / 4
                        expected.append(
                            keep % 4 == 0
                                ? starts[w]
                                : fold(
                                    base: starts[w], tape: chained[w].tape,
                                    tapeGB: chained[w].tapeGB, keep: keep % 4, valueHeads: hv))
                        actual.append(
                            fold(
                                base: state, tape: wide.step.tape, tapeGB: wide.step.tapeGB,
                                keep: keep, valueHeads: hv))
                    }
                    guard try Qwen4ExpWideWindows.bitEqual(expected, actual) else { return false }
                }
                return true
            }) ?? false
            if ok { passed.insert(rows) }
            Qwen4ExpWideWindows.report(
                "gdn deferred step \(rows) rows vs \(rows / 4) chained 4-row steps",
                ok ? "bit-exact, used" : "DIFFERENT or failed, not used")
        }
        wideLock.withLock { wideRows = passed }
    }
}
