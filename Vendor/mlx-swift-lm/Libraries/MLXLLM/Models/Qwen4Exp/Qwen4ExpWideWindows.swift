// Qwen4ExpWideWindows.swift — Wide GDN deferred step (W=32, 24 KiB TGP) & helpers.
import Foundation; import MLX; import MLXLMCommon; import MLXNN
enum Qwen4ExpWideWindows {
    static let widths: [Int] = (CBv2CopiedWide.opening.map { [$0] } ?? []) + [32]
    static let gdnEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_GDN")
    static let headEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_HEAD")
    static let foldWarmEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_WIDE_FOLD_WARM")
    static func edited(_ text: String, _ edits: [(String, String)]) -> String? {
        var o = text
        for (a, b) in edits { guard o.components(separatedBy: a).count == 2 else { return nil }; o = o.replacingOccurrences(of: a, with: b) }
        return o
    }
    static func report(_ w: String, _ r: String) { FileHandle.standardError.write(Data("[qwen4-wide-windows] \(w): \(r)\n".utf8)) }
    static func bitEqual(_ lhs: [MLXArray], _ rhs: [MLXArray]) throws -> Bool {
        guard lhs.count == rhs.count, !lhs.isEmpty else { return false }
        var cs = [MLXArray]()
        for (a, b) in zip(lhs, rhs) {
            guard a.shape == b.shape, a.dtype == b.dtype else { return false }
            let bt: DType = a.dtype.size == 2 ? .uint16 : (a.dtype.size == 1 ? .uint8 : .uint32)
            cs.append(all(a.view(dtype: bt) .== b.view(dtype: bt)))
        }
        try checkedEval(cs); return cs.allSatisfy { $0.item(Bool.self) }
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
            guard let source = wideSource(normLoop: rows >= 24) else { continue }
            out[rows] = MLXFast.metalKernel(
                name: "qwen4_gdn_window_step_deferred_wide\(rows)",
                inputNames: ["qkv", "zg", "ga", "gb", "st", "cw", "state_in", "alog", "dtb", "qs", "nw", "eps"],
                outputNames: ["y", "conv_stack", "state_final", "tape", "tape_gb", "y_sums"],
                source: source, header: Qwen4ExpGDNPackedWindow.header, ensureRowContiguous: false)
        }
        return out
    }()

    private static let wideLock = NSLock()
    nonisolated(unsafe) private static var wideLaunches: [Int: MLXFast.MLXFastKernel.Launch] = [:]
    nonisolated(unsafe) private static var wideRows: Set<Int> = []
    static var wideVerifiedRows: Set<Int> { wideLock.withLock { wideRows } }
    static func supports(positions: Int) -> Bool { positions <= 16 || wideVerifiedRows.contains(positions) }

    private static func wideLaunch(rows: Int, hk: Int, hv: Int, channels: Int, rps: Int) -> MLXFast.MLXFastKernel.Launch? {
        guard let kernel = wideKernels[rows] else { return nil }
        return wideLock.withLock {
            if let c = wideLaunches[rows] { return c }
            let b = kernel.prepare(
                template: [("T", MLX.DType.bfloat16), ("HK", hk), ("HV", hv), ("C", channels), ("S", rows), ("RPS", rps)],
                grid: (1024, 1, hv), threadGroup: (1024, 1, 1),
                outputShapes: [[1, rows, hv, 128], [1, rows, 3, channels], [1, hv, 128, 128], [1, rows, 3, hv, 128], [1, rows, hv, 2], [rows * hv * 16]],
                outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .float32])
            wideLaunches[rows] = b; return b
        }
    }

    static func wideStep(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray, checking: Bool = false, split: Bool? = nil
    ) -> (step: Step, normedSums: MLXArray)? {
        let rows = qkv.ndim == 3 ? qkv.dim(1) : 0, hk = gdn.numKHeads, hv = gdn.numVHeads
        let ch = gdn.convDim, rps = Qwen4ExpGDNFusedStep.rowsPerSimdgroup
        if split ?? Qwen4ExpGDNWideSplit.covers(rows) {
            let qS = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
            guard CBv2CopiedWide.widths.contains(rows), hk == 16, hv == 32, ch == 8192,
                qkv.shape == [1, rows, ch], convState.shape == [1, 3, ch], convState.dtype == .bfloat16,
                ssm.shape == [1, hv, 128, 128], ssm.dtype == .float32,
                Qwen4ExpGDNFusedStep.eligible(
                    qkv: qkv, z: z, a: a, b: b, convWeight: gdn.conv1d.weight, aLog: gdn.aLog,
                    dtBias: gdn.dtBias, qScale: qS, normWeight: gdn.norm.weight, keyHeads: hk,
                    valueHeads: hv, wide: true)
            else { return nil }
            return Qwen4ExpGDNWideSplit.step(
                gdn, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssm, qScale: qS)
        }
        // Wider windows: the 32-row step chained over 32-row slices (each slice
        // starts from the previous slice's final conv and recurrent state). The
        // tape covers every row, so a fold of any keep replays from `ssm`.
        if rows > 32, rows % 32 == 0, CBv2CopiedWide.widths.contains(rows),
            checking || wideVerifiedRows.contains(rows), qkv.shape == [1, rows, ch]
        {
            var c = convState, st = ssm
            var steps = [Step](), sums = [MLXArray]()
            for s in stride(from: 0, to: rows, by: 32) {
                let r = s ..< (s + 32)
                guard let h = wideStep(
                    gdn, qkv: qkv[0..., r, 0...], z: z[0..., r, 0..., 0...], a: a[0..., r, 0...],
                    b: b[0..., r, 0...], convState: c, ssm: st, checking: true, split: false)
                else { return nil }
                steps.append(h.step); sums.append(h.normedSums)
                c = contiguous(h.step.convStack.reshaped(32, 3, ch)[31 ..< 32])
                st = h.step.stateFinal
            }
            return (Step(normed: concatenated(steps.map(\.normed), axis: 1),
                         storedConv: concatenated(steps.map(\.convStack), axis: 1), stateFinal: st,
                         tape: concatenated(steps.map(\.tape), axis: 1),
                         tapeGB: concatenated(steps.map(\.tapeGB), axis: 1)),
                    concatenated(sums, axis: 0))
        }
        let qS = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        guard Qwen4ExpWideWindows.widths.contains(rows), checking || wideVerifiedRows.contains(rows),
            Qwen4ExpGDNPackedWindow.covers(hk: hk, hv: hv, rps: rps), qkv.shape == [1, rows, ch],
            convState.shape == [1, 3, ch], convState.dtype == .bfloat16, ssm.shape == [1, hv, 128, 128],
            ssm.dtype == .float32,
            Qwen4ExpGDNFusedStep.eligible(
                qkv: qkv, z: z, a: a, b: b, convWeight: gdn.conv1d.weight, aLog: gdn.aLog,
                dtBias: gdn.dtBias, qScale: qS, normWeight: gdn.norm.weight, keyHeads: hk,
                valueHeads: hv, wide: true),
            let launch = wideLaunch(rows: rows, hk: hk, hv: hv, channels: ch, rps: rps)
        else { return nil }
        let o = launch([qkv, z, a, b, convState, gdn.conv1d.weight, ssm, gdn.aLog, gdn.dtBias,
                        qS.reshaped([1]), gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)])
        guard o.count == 6 else { return nil }
        return (Step(normed: o[0], storedConv: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4]), o[5])
    }

    static func prepareWide(_ gdn: Qwen35GatedDeltaNet, vectorState: Bool) {
        wideLock.withLock { wideRows = [] }
        Qwen4ExpGDNWideSplit.publish([])
        guard Qwen4ExpWideWindows.gdnEnabled, verified, vectorState else { return }
        let hk = gdn.numKHeads, hv = gdn.numVHeads, ch = gdn.convDim
        let qS = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k
        var passed = Set<Int>()
        var splitPassed = Set<Int>()
        let all = Qwen4ExpWideWindows.widths + CBv2CopiedWide.widths.filter({ $0 > 32 }).sorted()
        for (rows, split) in all.map({ ($0, false) }) + (Qwen4ExpGDNWideSplit.enabled ? all.map { ($0, true) } : []) {
            if rows > 32, !passed.contains(32) { continue }
            let alone = rows % 32 != 0 && (rows > 32 || (split && !passed.contains(rows)))
            if !split, alone { continue }
            if split, !alone, !passed.contains(rows) { continue }
            var raceCase: [MLXArray] = []
            let ok = (try? withError { error -> Bool in
                for (i, sc) in [(Float(1), Float(0.1)), (4, 1), (0.05, 0)].enumerated() {
                    func rnd(_ sh: [Int], _ k: Int, _ f: Float) -> MLXArray {
                        MLXRandom.normal(sh, key: MLXRandom.key(UInt64(0x5744_0000 + rows * 64 + i * 8 + k))) * f
                    }
                    let end = ch + hv * 128
                    let p = rnd([1, rows, end + 2 * hv], 1, sc.0).asType(.bfloat16)
                    let cv = rnd([1, 3, ch], 2, sc.0).asType(.bfloat16), st = rnd([1, hv, 128, 128], 3, sc.1).asType(.float32)
                    try checkedEval([p, cv, st])
                    let qkv = p[0..., 0..., 0 ..< ch], z = p[0..., 0..., ch ..< end].reshaped(1, rows, hv, 128)
                    let b = p[0..., 0..., end ..< (end + hv)], a = p[0..., 0..., (end + hv) ..< (end + 2 * hv)]
                    if i == 0 {
                        raceCase = [qkv, z, a, b, cv, st]
                        if split, hk == 16, hv == 32, ch == 8192 {
                            Qwen4ExpGDNWideSplit.prepareRolling(rows, [
                                qkv, a, b, cv, gdn.conv1d.weight, gdn.aLog, gdn.dtBias, qS.reshaped([1]),
                            ])
                            Qwen4ExpGDNWideSplit.preparePairs(rows, state: st, inputs: [
                                qkv, a, b, cv, gdn.conv1d.weight, gdn.aLog, gdn.dtBias, qS.reshaped([1]),
                            ])
                        }
                    }
                    guard let wide = wideStep(gdn, qkv: qkv, z: z, a: a, b: b, convState: cv, ssm: st, checking: true, split: split) else { return false }
                    var chained = [Step](), starts = [MLXArray](), c = cv, s = st
                    for w in 0 ..< rows / 4 {
                        let r = (4 * w) ..< (4 * w + 4)
                        guard let one = step(qkv: qkv[0..., r], z: z[0..., r], a: a[0..., r], b: b[0..., r],
                            convState: c, convWeight: gdn.conv1d.weight, ssm: s, aLog: gdn.aLog, dtBias: gdn.dtBias,
                            qScale: qS, normWeight: gdn.norm.weight, eps: gdn.norm.eps, keyHeads: hk, valueHeads: hv, vec: true)
                        else { return false }
                        starts.append(s); chained.append(one); c = one.convStack.reshaped(4, 3, ch)[3 ..< 4]; s = one.stateFinal
                    }
                    try error.check()
                    var want = [concatenated(chained.map(\.normed), axis: 1), concatenated(chained.map(\.convStack), axis: 1),
                                s, concatenated(chained.map(\.tape), axis: 1), concatenated(chained.map(\.tapeGB), axis: 1)]
                    var got = [wide.step.normed, wide.step.convStack, wide.step.stateFinal, wide.step.tape, wide.step.tapeGB]
                    var sums = [MLXArray]()
                    for h in 0 ..< rows / 8 {
                        guard let ref = Qwen4ExpVerifyTile8.referenceLaneSums(wide.step.normed[0..., (8 * h) ..< (8 * h + 8)].reshaped(1, 8, -1)) else { return false }
                        sums.append(ref)
                    }
                    want.append(concatenated(sums, axis: 0)); got.append(wide.normedSums)
                    let checkedKeeps = [1, 3, 4, 5, 8, 11, rows - 4, rows - 1]
                    for keep in checkedKeeps {
                        let w = keep / 4
                        want.append(keep % 4 == 0 ? starts[w] : fold(base: starts[w], tape: chained[w].tape, tapeGB: chained[w].tapeGB, keep: keep % 4, valueHeads: hv))
                        got.append(fold(base: st, tape: wide.step.tape, tapeGB: wide.step.tapeGB, keep: keep, valueHeads: hv))
                    }
                    guard try Qwen4ExpWideWindows.bitEqual(want, got) else { return false }
                    if i == 0, (!split || alone), Qwen4ExpWideWindows.foldWarmEnabled {
                        let warmed = Set(checkedKeeps)
                        for keep in 1 ..< rows where !warmed.contains(keep) {
                            try checkedEval([
                                fold(base: st, tape: wide.step.tape, tapeGB: wide.step.tapeGB, keep: keep, valueHeads: hv),
                            ])
                        }
                    }
                }
                return true
            }) ?? false
            // Bit-exact is not enough: race it per width (32c: slower at W32). A width above 32 that is
            // not a multiple of it has no stock wide step to race, so its check alone decides.
            let c = raceCase, faster = !split || !ok || alone ? ok : ((try? withError { _ in try Qwen4ExpKernelChoice.preferAlternative(
                "gdn wide split rows=\(rows)", outputs: 6, timeGraphConstruction: false, trials: 12, cutoff: 0.985) { alt, _ in
                guard c.count == 6, let r = wideStep(gdn, qkv: c[0], z: c[1], a: c[2], b: c[3], convState: c[4], ssm: c[5],
                    checking: true, split: alt) else { return [] }
                // The parity checks above deliberately rebuild every possible
                // prefix. Time the six actual evaluation roots instead. With
                // final-only storage, a rejected window builds just one slice.
                return [r.step.normed, r.step.storedConv, r.step.stateFinal, r.step.tape, r.step.tapeGB, r.normedSums]
            } }) ?? false)
            if faster {
                if split {
                    splitPassed.insert(rows)
                    if alone { passed.insert(rows) }
                } else {
                    passed.insert(rows)
                }
            }
            Qwen4ExpWideWindows.report("gdn deferred wide \(rows)\(split ? " split" : "")", !ok ? "MISMATCH, off" : (faster ? "bit-exact, used" : "slower, off"))
        }
        wideLock.withLock { wideRows = passed }
        Qwen4ExpGDNWideSplit.publish(splitPassed)
    }
}

/// PR #650 (@spariev): wide step in 3 launches, tape prefetched a step ahead; per width only if
/// bit-exact and raced faster. Kill: `DARKBLOOM_QWEN4_GDN_WIDE_SPLIT=0`.
enum Qwen4ExpGDNWideSplit {
    static let enabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_WIDE_SPLIT")
    private static let lock = NSLock()
    nonisolated(unsafe) private static var rows: Set<Int> = []
    static func covers(_ w: Int) -> Bool { lock.withLock { rows.contains(w) } }
    static func publish(_ r: Set<Int>) {
        lock.withLock {
            rows = r
            if r.isEmpty { launches.removeAll() }
        }
    }

    private static let header = Qwen4ExpGDNPackedWindow.header
        + (Qwen4ExpLaneSums.on("gdn") ? "" : Qwen4ExpLaneSums.header)
    private static let producer = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_split_rows",
        inputNames: ["qkv", "ga", "gb", "st", "cw", "alog", "dtb", "qs"],
        outputNames: ["conv_stack", "tape", "tape_gb"], source: producerSource, header: header,
        ensureRowContiguous: false)
    private static let rollingEnabled = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_ROLLING_ROWS")
    private static let rolling = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_rolling_rows",
        inputNames: ["qkv", "ga", "gb", "st", "cw", "alog", "dtb", "qs"],
        outputNames: ["conv_stack", "tape", "tape_gb"], source: rollingSource, header: header,
        ensureRowContiguous: false)
    private static let quadDelta = Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_QUAD_DELTA")
    private static let recurrence = MLXFast.metalKernel(
        name: quadDelta ? "qwen4_gdn_wide_split_quad_delta" : "qwen4_gdn_wide_split_state",
        inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: recurrenceSource,
        header: header + (quadDelta ? "\n#define QWEN4_QUAD_DELTA 1\n" : "\n#define QWEN4_QUAD_DELTA 0\n"),
        ensureRowContiguous: true)
    private static let pairRecurrence = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_pair_recurrence",
        inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: pairSource, header: header,
        ensureRowContiguous: true)
    private static let rotatedPair = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_rotated_pair",
        inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: pairSource,
        header: header + "\n#define QWEN4_GDN_PAIR_ROTATED 1\n",
        ensureRowContiguous: true)
    private static let eightRows = MLXFast.metalKernel(
        name: "qwen4_gdn_eight_rows",
        inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: pairSource,
        header: header + "\n#define QWEN4_GDN_PAIR_ROTATED 1\n#define QWEN4_GDN_EIGHT_ROWS 1\n",
        ensureRowContiguous: true)
    private static let eightStored = MLXFast.metalKernel(
        name: "qwen4_gdn_eight_stored",
        inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: pairSource,
        header: header + "\n#define QWEN4_GDN_PAIR_ROTATED 1\n#define QWEN4_GDN_EIGHT_ROWS 1\n#define QWEN4_PAIR_STORE 1\n",
        ensureRowContiguous: true)
    private static let openingPair = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_pair_opening",
        inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: pairSource, header: header + "\n#define QWEN4_PAIR_PREFETCH 1\n",
        ensureRowContiguous: true)
    private static func pairedStore(_ opening: Bool) -> MLXFast.MLXFastKernel {
        MLXFast.metalKernel(
            name: opening ? "qwen4_gdn_opening_store" : "qwen4_gdn_wide_store",
            inputNames: ["state_in", "tape", "tape_gb"], outputNames: ["y", "state_final"],
            source: pairSource,
            header: header + "\n#define QWEN4_GDN_PAIR_ROTATED 1\n#define QWEN4_PAIR_STORE 1\n"
                + (opening ? "#define QWEN4_PAIR_PREFETCH 1\n" : ""),
            ensureRowContiguous: true)
    }
    private static let norm = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_split_norm", inputNames: ["yr", "zg", "nw", "eps"],
        outputNames: ["y", "y_sums"], source: normSource, header: header,
        ensureRowContiguous: false)
    private static let packedNorm = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_split_packed_norm", inputNames: ["yr", "zg", "nw", "eps"],
        outputNames: ["y", "y_sums"], source: normSource,
        header: header + "\n#define QWEN4_GDN_NORM_PACK 1\n", ensureRowContiguous: false)
    private typealias Launch = MLXFast.MLXFastKernel.Launch

    private static func normInputs(_ w: Int) -> [[MLXArray]] {
        var inputs = [[MLXArray]]()
        for i in 0 ..< 3 {
            func sample(_ dims: [Int], _ j: Int, _ scale: Float) -> MLXArray {
                let seed = UInt64(0x4750_0000 + w * 163 + i * 7 + j)
                return (MLXRandom.normal(dims, key: MLXRandom.key(seed)) * scale).asType(.bfloat16)
            }
            let y = sample([1, w, 32, 128], 0, [1, 32, 0.001][i])
            let z = sample([1, w, 64, 128], 1, 2)[0..., 0..., 32..., 0...]
            inputs.append([y, i == 0 ? contiguous(z) : z, sample([128], 2, 1), MLXArray([Float(1e-6)])])
        }
        return inputs
    }

    static func accelerateNormalized(
        _ pair: Qwen4ExpWideWindow.SumPair, _ banks: [(QuantizedLinear, MLXArray)]
    ) -> Bool {
        guard enabled, let plan = pair.matrix, !banks.isEmpty, plan.bank.stream == .default,
            plan.bank.k == 4096, plan.bank.n == 2048 else { return false }
        let w = plan.w
        return (try? withError { fault -> Bool in
            let inputs = normInputs(w)
            try checkedEval(inputs.flatMap { $0 })
            let raw = norm.prepare(
                template: [("T", DType.bfloat16), ("S", w)], grid: (32, 32, w), threadGroup: (32, 16, 1),
                outputShapes: [[1, w, 32, 128], [w * 512]], outputDTypes: [.bfloat16, .float32])
            var tables = [[MLXArray]]()
            for (q, bias) in banks {
                guard let t = plan.bank.table(q.weight, q.scales, bias, inTrace: false),
                    t.count == 2 else { return false }
                tables.append(t)
            }
            func run(_ alternate: Bool, _ i: Int) -> [MLXArray] {
                let j = i % banks.count, input = inputs[i % inputs.count]
                let (q, bias) = banks[j]
                if !alternate, let pack = pair.normPack {
                    let packed = pack(input)
                    guard packed.count == 2 else { return [] }
                    return plan.project([packed[0], tables[j][0], tables[j][1], packed[1]])
                }
                let y = raw(input)
                guard y.count == 2 else { return [] }
                let x = y[0].reshaped(1, w, 4096)
                if alternate {
                    return Qwen4ExpAccelQ8.serve(q, bias, x, k: 4096, n: 2048).map { [$0] } ?? []
                }
                return pair.project([x, q.weight, q.scales, bias], sums: y[1])
            }
            for i in 0 ..< max(banks.count, inputs.count) {
                let ref = run(false, i), got = run(true, i)
                guard ref.count == 1, got.count == 1,
                    try Qwen4ExpWideWindows.bitEqual(ref, got) else { return false }
            }
            try fault.check()
            let win = try Qwen4ExpKernelChoice.preferAlternative(
                "gdn normalized accel \(w)", outputs: 4, timeGraphConstruction: false,
                trials: 16, cutoff: 0.985, rotateCases: true
            ) { alt, i in
                (0 ..< 4).flatMap { run(alt, i * 4 + $0) }
            }
            try fault.check()
            return win
        }) ?? false
    }

    /// Compare the raw packed pairs, every FP32 sum, then the projected values.
    /// The timed calls include the normalization and projection on both sides.
    static func selectPackedNorm(
        _ plan: Qwen4ExpWideWindow.MatrixBank.Plan,
        _ banks: [(QuantizedLinear, MLXArray)]
    ) -> MLXFast.MLXFastKernel.Launch? {
        let w = plan.w
        guard !banks.isEmpty, w >= 64, w % 8 == 0, plan.bank.stream == .default,
            plan.bank.k == 4096, plan.bank.n == 2048 else { return nil }
        return try? withError { fault -> Launch? in
            let t: [(String, any KernelTemplateArg)] = [("T", DType.bfloat16), ("S", w)]
            let old = norm.prepare(
                template: t, grid: (32, 32, w), threadGroup: (32, 16, 1),
                outputShapes: [[1, w, 32, 128], [w * 512]], outputDTypes: [.bfloat16, .float32])
            let candidate = packedNorm.prepare(
                template: t, grid: (32, 32, w), threadGroup: (32, 16, 1),
                outputShapes: [[w * 2048], [w * 512]], outputDTypes: [.uint32, .float32])
            let inputs = normInputs(w)
            try checkedEval(inputs.flatMap { $0 })
            var tables = [[MLXArray]]()
            for (q, bias) in banks {
                guard let id = Qwen4ExpWideWindow.MatrixBank.key(q.weight, q.scales, bias),
                    let table = plan.bank.entries[id], table.count == 2 else { return nil }
                tables.append(table)
            }
            func prepare(_ alt: Bool, _ i: Int) -> [MLXArray] {
                let a = inputs[i % inputs.count]
                if alt { return candidate(a) }
                let y = old(a)
                guard y.count == 2 else { return [] }
                return plan.fromSums([y[0].reshaped(1, w, 4096), y[1]])
            }
            func project(_ alt: Bool, _ i: Int) -> [MLXArray] {
                let table = tables[i % tables.count]
                if !alt, let direct = plan.direct {
                    let y = old(inputs[i % inputs.count])
                    guard y.count == 2 else { return [] }
                    return direct([y[0].reshaped(1, w, 4096), table[0], table[1], y[1]])
                }
                let a = prepare(alt, i)
                guard a.count == 2 else { return [] }
                return plan.project([a[0], table[0], table[1], a[1]])
            }
            for i in inputs.indices {
                guard try Qwen4ExpWideWindows.bitEqual(prepare(false, i), prepare(true, i))
                else { return nil }
            }
            for i in tables.indices {
                guard try Qwen4ExpWideWindows.bitEqual(project(false, i), project(true, i))
                else { return nil }
            }
            try fault.check()
            let win = try Qwen4ExpKernelChoice.preferAlternative(
                "gdn packed norm \(w)", outputs: 4, timeGraphConstruction: false,
                trials: 16, cutoff: 0.985
            ) { alt, i in
                (0 ..< 4).flatMap { project(alt, i * 4 + $0) }
            }
            try fault.check()
            return win ? candidate : nil
        }
    }
    private struct Produce {
        let run: Launch
        let width: Int
        var finalOnly: Bool = false

        func callAsFunction(_ inputs: [MLXArray]) -> [MLXArray] {
            let output = run(inputs)
            guard !finalOnly, width > 0, output.count == 3 else { return output }
            // Consecutive convolution states share two of their three taps.
            // The last window ends at (width + 2) * 8192, exactly the allocation.
            // The overlapping view is read-only, including on a partial replay.
            let stack = asStrided(
                output[0], [1, width, 3, 8192], strides: [(width + 2) * 8192, 8192, 8192, 1])
            return [stack, output[1], output[2]]
        }
    }
    nonisolated(unsafe) private static var launches: [Int: (Produce, Launch, Launch)] = [:]

    static func prepareRolling(_ w: Int, _ inputs: [MLXArray]) {
        guard rollingEnabled, w >= 8, w % 8 == 0 else { return }
        let (original, update, normalize) = launch(w)
        // Only race the producer. The full split step is still checked against
        // chained four-row steps, including recurrent state and partial keeps.
        do {
            let selected = try withError { error -> Produce in
                let reference = original(inputs)
                guard reference.count == 3 else { return original }
                try checkedEval(reference)
                var best = original
                let tryFinal = w >= 24 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_CONV_REPLAY")
                for choice in tryFinal ? [4, 8, 0] : [4, 8] {
                    let finalOnly = choice == 0
                    let chunk = finalOnly ? 8 : choice
                    let candidate = Produce(run: rolling.prepare(
                        template: [("T", DType.bfloat16), ("S", w), ("CHUNK", chunk),
                            ("FINAL_ONLY", finalOnly ? 1 : 0)],
                        grid: (32, 65, w / chunk), threadGroup: (32, 1, 1),
                        outputShapes: [[1, finalOnly ? 3 : w + 2, 8192], [1, w, 3, 32, 128], [1, w, 32, 2]],
                        outputDTypes: [.bfloat16, .bfloat16, .float32]), width: w, finalOnly: finalOnly)
                    var got = candidate(inputs)
                    if finalOnly, got.count == 3 {
                        let replay = Qwen4ExpGDNDeferred.ConvReplay(previous: inputs[3], projected: inputs[0])
                        got[0] = replay.stack(final: got[0])
                    }
                    try error.check()
                    guard try Qwen4ExpWideWindows.bitEqual(reference, got) else { continue }
                    let prior = best
                    let win = try Qwen4ExpKernelChoice.preferAlternative(
                        "gdn rolling rows=\(w) chunk=\(chunk) final=\(finalOnly)", outputs: 3,
                        timeGraphConstruction: true, trials: 16, cutoff: 0.975
                    ) { alt, _ in (alt ? candidate : prior)(inputs) }
                    try error.check()
                    if win { best = candidate }
                }
                return best
            }
            lock.withLock { launches[w] = (selected, update, normalize) }
        } catch {
            Qwen4ExpWideWindows.report("gdn rolling rows=\(w)", "kept original")
        }
    }

    // Compare both returned arrays, including the FP32 final state. This runs
    // before the split path is checked against the chain of four-row steps.
    static func preparePairs(_ w: Int, state: MLXArray, inputs: [MLXArray]) {
        guard w >= 24, quadDelta, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PAIR_ROWS") else { return }
        let (makeTape, original, normalize) = launch(w)
        do {
            let faster = try withError { error -> Launch? in
                let rows = makeTape(inputs)
                guard rows.count == 3 else { return nil }
                let args = [state, rows[1], rows[2]]
                let pair = pairRecurrence.prepare(
                    template: [("T", DType.bfloat16), ("S", w)],
                    grid: (32, 32, 32), threadGroup: (32, 2, 1),
                    outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]],
                    outputDTypes: [.bfloat16, .float32])
                let reference = original(args), got = pair(args)
                try error.check()
                guard reference.count == 2, try Qwen4ExpWideWindows.bitEqual(reference, got) else { return nil }
                let wins = try Qwen4ExpKernelChoice.preferAlternative(
                    "gdn paired rows=\(w)", outputs: 8,
                    timeGraphConstruction: false, trials: 22, cutoff: 0.99
                ) { alt, _ in
                    let run = alt ? pair : original
                    return run(args) + run(args) + run(args) + run(args)
                }
                try error.check()
                return wins ? pair : nil
            }
            if let faster { lock.withLock { launches[w] = (makeTape, faster, normalize) } }
            let opening = w <= 24
            guard (opening && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_OPENING_PAIR"))
                || (w >= 64 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_ROTATE_PAIR"))
            else { return }
            let prior = faster ?? original
            // Keep the first decision if this specialization cannot compile
            // or fails against the actual winner. No changes to the tape.
            let pick = try withError { error -> Launch? in
                let rows = makeTape(inputs)
                guard rows.count == 3 else { return nil }
                let args = [state, rows[1], rows[2]]
                let trial = (opening ? openingPair : rotatedPair).prepare(
                    template: [("T", DType.bfloat16), ("S", w)],
                    grid: (32, 32, 32), threadGroup: (32, opening ? 1 : 2, 1),
                    outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]],
                    outputDTypes: [.bfloat16, .float32])
                let reference = prior(args), got = trial(args)
                try error.check()
                guard reference.count == 2, try Qwen4ExpWideWindows.bitEqual(reference, got) else { return nil }
                let wins = try Qwen4ExpKernelChoice.preferAlternative(
                    "gdn \(opening ? "opening" : "rotated") pair rows=\(w)", outputs: 8,
                    timeGraphConstruction: false, trials: opening ? 28 : 22, cutoff: 0.985
                ) { alt, _ in
                    let run = alt ? trial : prior
                    return run(args) + run(args) + run(args) + run(args)
                }
                try error.check()
                return wins ? trial : nil
            }
            if let pick { lock.withLock { launches[w] = (makeTape, pick, normalize) } }
            var winning = pick ?? prior
            if w == 24 || w == 104 || w == 128,
                Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PAIR_STORE")
            {
                let active = winning
                let stored = try withError { error -> Launch? in
                    let rows = makeTape(inputs)
                    guard rows.count == 3 else { return nil }
                    let args = [state, rows[1], rows[2]]
                    let trial = pairedStore(opening).prepare(
                        template: [("T", DType.bfloat16), ("S", w)],
                        grid: (32, 32, 32), threadGroup: (32, opening ? 1 : 2, 1),
                        outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]],
                        outputDTypes: [.bfloat16, .float32])
                    let reference = active(args), got = trial(args)
                    try error.check()
                    guard reference.count == 2, try Qwen4ExpWideWindows.bitEqual(reference, got) else { return nil }
                    let wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "gdn paired store rows=\(w)", outputs: 8,
                        timeGraphConstruction: false, trials: 31, cutoff: 0.995
                    ) { alt, _ in
                        let run = alt ? trial : active
                        return run(args) + run(args) + run(args) + run(args)
                    }
                    try error.check()
                    return wins ? trial : nil
                }
                if let stored {
                    winning = stored
                    lock.withLock { launches[w] = (makeTape, stored, normalize) }
                }
            }
            guard w >= 64, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_EIGHT_ROWS") else { return }
            let current = winning
            let chosen = try withError { error -> Launch? in
                let rows = makeTape(inputs)
                guard rows.count == 3 else { return nil }
                let args = [state, rows[1], rows[2]]
                let trial = eightRows.prepare(
                    template: [("T", DType.bfloat16), ("S", w)],
                    grid: (32, 16, 32), threadGroup: (32, 2, 1),
                    outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]],
                    outputDTypes: [.bfloat16, .float32])
                let reference = current(args), got = trial(args)
                try error.check()
                guard reference.count == 2, try Qwen4ExpWideWindows.bitEqual(reference, got) else { return nil }
                let wins = try Qwen4ExpKernelChoice.preferAlternative(
                    "gdn eight rows=\(w)", outputs: 8,
                    timeGraphConstruction: false, trials: 24, cutoff: 0.985
                ) { alt, _ in
                    let run = alt ? trial : current
                    return run(args) + run(args) + run(args) + run(args)
                }
                try error.check()
                return wins ? trial : nil
            }
            if let chosen {
                winning = chosen
                lock.withLock { launches[w] = (makeTape, chosen, normalize) }
            }
            // Each half group owns four rows. Exchange rounded outputs in pairs
            // and store lanes zero and two, keeping the same arithmetic.
            if Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_EIGHT_PAIR_WRITE") {
                let incumbent = winning
                let paired = try withError { error -> Launch? in
                    let rows = makeTape(inputs)
                    guard rows.count == 3 else { return nil }
                    let args = [state, rows[1], rows[2]]
                    let trial = eightStored.prepare(
                        template: [("T", DType.bfloat16), ("S", w)],
                        grid: (32, 16, 32), threadGroup: (32, 2, 1),
                        outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]],
                        outputDTypes: [.bfloat16, .float32])
                    let original = incumbent(args), got = trial(args)
                    try error.check()
                    guard original.count == 2, try Qwen4ExpWideWindows.bitEqual(original, got) else { return nil }
                    let wins = try Qwen4ExpKernelChoice.preferAlternative(
                        "gdn eight paired writes rows=\(w)", outputs: 8,
                        timeGraphConstruction: false, trials: 24, cutoff: 0.985
                    ) { alt, _ in
                        let run = alt ? trial : incumbent
                        return run(args) + run(args) + run(args) + run(args)
                    }
                    try error.check()
                    return wins ? trial : nil
                }
                if let paired { lock.withLock { launches[w] = (makeTape, paired, normalize) } }
            }
        } catch {
            Qwen4ExpWideWindows.report("gdn paired rows=\(w)", "kept original")
        }
    }

    private static func launch(_ w: Int) -> (Produce, Launch, Launch) {
        lock.withLock {
            if let c = launches[w] { return c }
            let t: [(String, any KernelTemplateArg)] = [("T", DType.bfloat16), ("S", w)]
            let c = (
                Produce(run: producer.prepare(
                    template: t, grid: (32, 65, w), threadGroup: (32, 1, 1),
                    outputShapes: [[1, w, 3, 8192], [1, w, 3, 32, 128], [1, w, 32, 2]],
                    outputDTypes: [.bfloat16, .bfloat16, .float32]), width: 0),
                recurrence.prepare(
                    template: t, grid: (32, 32, 32), threadGroup: (32, 2, 1),
                    outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]], outputDTypes: [.bfloat16, .float32]),
                norm.prepare(
                    template: t, grid: (32, 32, w), threadGroup: (32, 16, 1),
                    outputShapes: [[1, w, 32, 128], [w * 512]], outputDTypes: [.bfloat16, .float32])
            )
            launches[w] = c
            return c
        }
    }

    /// The caller has checked shapes and dtypes (`wideStep`).
    static func step(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray, qScale: MLXArray
    ) -> (step: Qwen4ExpGDNDeferred.Step, normedSums: MLXArray) {
        let (p, r, n) = launch(qkv.dim(1))
        let rows = p([qkv, a, b, convState, gdn.conv1d.weight, gdn.aLog, gdn.dtBias, qScale.reshaped([1])])
        let state = r([ssm, rows[1], rows[2]])
        let operands = [state[0], z, gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)]
        let out = n(operands)
        let projection = Qwen4ExpWideWindow.normalizedProjection(
            gdn.outProj, width: qkv.dim(1), inputs: operands, normalized: out[0])
        let history = p.finalOnly
            ? Qwen4ExpGDNDeferred.ConvReplay(previous: convState, projected: qkv) : nil
        return (.init(normed: out[0], storedConv: rows[0], stateFinal: state[1], tape: rows[1],
                      tapeGB: rows[2], replayConv: history, packedProjection: projection), out[1])
    }

    private static let producerSource = """
        constexpr int HK = 16, HV = 32, C = 8192;
        constexpr int D = 128; constexpr int n_per_t = 4; using V = metal::vec<T, 4>;
        const uint lane = thread_index_in_simdgroup;
        const uint stream = threadgroup_position_in_grid.y; const int s = int(threadgroup_position_in_grid.z);
        if (stream == 2 * HK + HV) { const uint hv = lane;
          const T av = ga[s * ga_strides[1] + hv * ga_strides[2]];
          const T bv = gb[s * gb_strides[1] + hv * gb_strides[2]];
          const T sum = av + dtb[hv * dtb_strides[0]];
          const T sp = Qwen4StepLogAddExp()(sum, static_cast<T>(0));
          const float decay = -metal::precise::exp(static_cast<float>(alog[hv * alog_strides[0]]));
          const float scaled = decay * static_cast<float>(sp);
          const float g = metal::precise::exp(scaled);
          const float beta = static_cast<float>(Qwen4StepSigmoid()(bv));
          tape_gb[(s * HV + hv) * 2] = g;
          tape_gb[(s * HV + hv) * 2 + 1] = beta;
          return; }
        const uint which = stream < HK ? 0 : (stream < 2 * HK ? 1 : 2);
        const uint channel = stream * D + 4 * lane;
        V rows[4];
        for (int tap = 0; tap < 4; ++tap) {
          const int j = s + tap;
          rows[tap] = j < 3
          ? qwen4_gdn_read4(st + j * st_strides[1] + channel * st_strides[2], st_strides[2])
          : qwen4_gdn_read4(qkv + (j - 3) * qkv_strides[1] + channel * qkv_strides[2],
          qkv_strides[2]);
          // Taps 1, 2 and 3 are exactly the next conv state.
          if (tap != 0) {
            *(device V*)(conv_stack + (s * 3 + tap - 1) * C + channel) = rows[tap];
          }
        }
        V x;
        for (int i = 0; i < 4; ++i) {
          const V w = qwen4_gdn_read4(cw + (channel + uint(i)) * cw_strides[0], cw_strides[1]);
          float acc = 0.0;
          for (int tap = 0; tap < 4; ++tap) {
            acc += static_cast<float>(rows[tap][i]) * w[tap];
          }
          const T conv = static_cast<T>(acc);
          const T sig = Qwen4StepConvSigmoid()(conv);
          x[i] = conv * sig;
        }
        if (which != 2) {
          T total = static_cast<T>(0);
          for (int i = 0; i < 4; ++i) {
            const T squared = x[i] * x[i];
            total = squared + total;
          }
          total = static_cast<T>(simd_sum(static_cast<float>(total)));
          total = static_cast<T>(0) + total;
          const T shifted = total + static_cast<T>(1e-6f);
          const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
          const T scale = qs[0];
          for (int i = 0; i < 4; ++i) {
            T yv = x[i] * inv;
            if (which == 0) yv = yv * scale;
            x[i] = yv;
          }
        }
        if (which == 2) *(device V*)(tape + ((s * 3 + 2) * HV + (stream - 2 * HK)) * D + 4 * lane) = x;
        else { const uint h = (stream % HK) * 2; device T* o = tape + ((s * 3 + which) * HV + h) * D + 4 * lane; *(device V*)o = x; *(device V*)(o + D) = x; }
        """
    private static let rollingSource = """
        constexpr int HK = 16, HV = 32, C = 8192;
        constexpr int D = 128; constexpr int n_per_t = 4; using V = metal::vec<T, 4>;
        const uint lane = thread_index_in_simdgroup;
        const uint stream = threadgroup_position_in_grid.y;
        // Reuse the filter and three overlapping rows in each lane.
        const int first = int(threadgroup_position_in_grid.z) * CHUNK;
        if (stream == 2 * HK + HV) {
          const uint hv = lane;
          for (int s = first; s < first + CHUNK; ++s) {
            const T av = ga[s * ga_strides[1] + hv * ga_strides[2]];
            const T bv = gb[s * gb_strides[1] + hv * gb_strides[2]];
            const T sum = av + dtb[hv * dtb_strides[0]];
            const T sp = Qwen4StepLogAddExp()(sum, static_cast<T>(0));
            const float decay = -metal::precise::exp(static_cast<float>(alog[hv * alog_strides[0]]));
            const float scaled = decay * static_cast<float>(sp);
            const float g = metal::precise::exp(scaled);
            const float beta = static_cast<float>(Qwen4StepSigmoid()(bv));
            tape_gb[(s * HV + hv) * 2] = g;
            tape_gb[(s * HV + hv) * 2 + 1] = beta;
          }
          return;
        }
        const uint which = stream < HK ? 0 : (stream < 2 * HK ? 1 : 2);
        const uint channel = stream * D + 4 * lane;
        V rows[4], weights[4];
        for (int i = 0; i < 4; ++i) {
          weights[i] = qwen4_gdn_read4(cw + (channel + uint(i)) * cw_strides[0], cw_strides[1]);
        }
        for (int j = 0; j < 3; ++j) {
          const int from = first + j;
          rows[j] = from < 3
            ? qwen4_gdn_read4(st + from * st_strides[1] + channel * st_strides[2], st_strides[2])
            : qwen4_gdn_read4(qkv + (from - 3) * qkv_strides[1] + channel * qkv_strides[2], qkv_strides[2]);
        }
        for (int s = first; s < first + CHUNK; ++s) {
          rows[3] = qwen4_gdn_read4(qkv + s * qkv_strides[1] + channel * qkv_strides[2], qkv_strides[2]);
          if constexpr (FINAL_ONLY != 0) {
            // Prefix replay can read the original projection directly.
            if (s >= S - 3) *(device V*)(conv_stack + (s - (S - 3)) * C + channel) = rows[3];
          } else {
            // Slots 0 and 1 are the last two entries of the input state.
            // Each step writes only its new tap to the shared history.
            if (s == 0) {
              *(device V*)(conv_stack + channel) = rows[1];
              *(device V*)(conv_stack + C + channel) = rows[2];
            }
            *(device V*)(conv_stack + (s + 2) * C + channel) = rows[3];
          }
          V x;
          for (int i = 0; i < 4; ++i) {
            const V w = weights[i];
            float acc = 0.0;
            for (int tap = 0; tap < 4; ++tap) {
              acc += static_cast<float>(rows[tap][i]) * w[tap];
            }
            const T conv = static_cast<T>(acc);
            const T sig = Qwen4StepConvSigmoid()(conv);
            x[i] = conv * sig;
          }
          if (which != 2) {
            T total = static_cast<T>(0);
            for (int i = 0; i < 4; ++i) {
              const T squared = x[i] * x[i];
              total = squared + total;
            }
            total = static_cast<T>(simd_sum(static_cast<float>(total)));
            total = static_cast<T>(0) + total;
            const T shifted = total + static_cast<T>(1e-6f);
            const T inv = static_cast<T>(metal::precise::rsqrt(static_cast<float>(shifted)));
            const T scale = qs[0];
            for (int i = 0; i < 4; ++i) {
              T yv = x[i] * inv;
              if (which == 0) yv = yv * scale;
              x[i] = yv;
            }
          }
          if (which == 2) *(device V*)(tape + ((s * 3 + 2) * HV + (stream - 2 * HK)) * D + 4 * lane) = x;
          else { const uint h = (stream % HK) * 2; device T* o = tape + ((s * 3 + which) * HV + h) * D + 4 * lane; *(device V*)o = x; *(device V*)(o + D) = x; }
          rows[0] = rows[1]; rows[1] = rows[2]; rows[2] = rows[3];
        }
        """

    private static let recurrenceSource = """
        constexpr int HV = 32;
        constexpr int D = 128; using V = metal::vec<T, 4>;
        // Two SIMD groups update adjacent sets of four independent value rows.
        const uint lane = thread_index_in_simdgroup, hv = threadgroup_position_in_grid.z;
        const uint row = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u;
        const device float* sp = state_in + (hv * D + row) * D;
        float4 state[4];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 4; ++r) state[r] = *(const device float4*)(sp + r * D + 4 * lane);
        const device T* tp = tape + hv * D + 4 * lane;
        const device T* vp = tape + (2 * HV + hv) * D + row;
        const device float2* gp = (const device float2*)tape_gb + hv;
        device T* yp = y + hv * D + row + lane;
        float2 ngb = *gp; float4 nk = float4(*(const device V*)(tp + HV * D)), nq = float4(*(const device V*)tp);
        #if QWEN4_QUAD_DELTA
        T nv = vp[lane & 3u];
        #else
        V nv = *(const device V*)vp;
        #endif
        _Pragma("clang loop unroll_count(8)")
        for (int s = 0; s < S; ++s) {
          const float2 gb_ = ngb; const float g_v = gb_.x, beta_v = gb_.y;
          const float4 k_vec = nk, q_vec = nq;
        #if QWEN4_QUAD_DELTA
          const T v_here = nv;
        #else
          const V v_vec0 = nv;
        #endif
          // On longer windows keep the final unrolled iteration uniform.
          // Re-reading the last valid row leaves no next value to consume.
          if (S >= 64 || s + 1 < S) {
            const uint n = min(uint(s + 1), uint(S - 1));
            tp = tape + hv * D + 4 * lane + n * 3u * HV * D;
            vp = tape + (2 * HV + hv) * D + row + n * 3u * HV * D;
            gp = (const device float2*)tape_gb + hv + n * HV;
            ngb = *gp; nk = float4(*(const device V*)(tp + HV * D));
            nq = float4(*(const device V*)tp);
        #if QWEN4_QUAD_DELTA
            nv = vp[lane & 3u];
        #else
            nv = *(const device V*)vp;
        #endif
          }
          float kv_mem[4], out[4];
          for (int r = 0; r < 4; ++r) {
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
            state[r] *= g_v;
            const float s0 = fma(state[r][0], k_vec[0], 0.0f);
            const float c1 = state[r][1] * k_vec[1];
            const float s1 = s0 + c1;
            const float e1 = (s1 - s0) - c1;
            const float c2 = state[r][2] * k_vec[2] - e1;
            const float s2 = s1 + c2;
            const float e2 = (s2 - s1) - c2;
            kv_mem[r] = s2 + (state[r][3] * k_vec[3] - e2);
          }
        #if QWEN4_QUAD_DELTA
          // The original butterfly leaves lane l with row l mod 4.
          // Compute the correction there. Only the final four scalars
          // need to be shared within the quad, not the whole V vector.
          const float reduced = qwen4_lane_sum<4>(kv_mem, lane);
          const float own = (static_cast<float>(v_here) - reduced) * beta_v;
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < 4; ++j) kv_mem[j] = quad_broadcast(own, ushort(j));
        #else
          qwen4_all_sum4(kv_mem + 0, lane);
        #endif
          for (int r = 0; r < 4; ++r) {
        #if QWEN4_QUAD_DELTA
            const float delta = kv_mem[r];
        #else
            const float delta = (static_cast<float>(v_vec0[r]) - kv_mem[0 + r]) * beta_v;
        #endif
            state[r] += k_vec * delta;
            float o_ = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) o_ += state[r][i] * q_vec[i];
            out[r] = o_;
          }
          const float mine = qwen4_lane_sum<4>(out, lane);
          if (lane < 4u) *yp = static_cast<T>(mine);
          yp += HV * D;
        }
        device float* so = state_final + (hv * D + row) * D;
        for (int r = 0; r < 4; ++r) *(device float4*)(so + r * D + 4 * lane) = state[r];
        """
    private static let pairSource = """
        // Each half of the SIMD group owns R independent rows.
        // A lane holds two consecutive four-column blocks per row.
        #if defined(QWEN4_GDN_EIGHT_ROWS)
        constexpr int HV = 32, D = 128, R = 4, H = 2;
        #else
        constexpr int HV = 32, D = 128, R = 2, H = 2;
        #endif
        using V = metal::vec<T, 4>;
        const uint lane = thread_index_in_simdgroup, hv = threadgroup_position_in_grid.z;
        const uint cl = lane & 15u, part = lane / 16u;
        #if defined(QWEN4_PAIR_PREFETCH)
        const uint row = (threadgroup_position_in_grid.y * 1u + simdgroup_index_in_threadgroup) * (2u * R) + part * R;
        #else
        const uint row = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * (2u * R) + part * R;
        #endif
        const uint loc = cl & uint(R - 1);
        const device float* sp = state_in + (hv * D + row) * D;
        // In the rotated version, registers 0 and 1 always hold the row
        // whose correction this lane owns. The remaining pairs follow
        // the XOR distance to that owner, fixed across the recurrence.
        auto physical = [&](uint r) {
        #if defined(QWEN4_GDN_PAIR_ROTATED)
          return (r / H) ^ loc;
        #else
          return r / H;
        #endif
        };
        float4 state[R * H];
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R * H; ++r) state[r] = *(const device float4*)(sp + physical(uint(r)) * D + 4 * (cl * H + r % H));
        const device T* tp = tape + hv * D + 4 * H * cl;
        const device T* vp = tape + (2 * HV + hv) * D + row;
        const device float2* gp = (const device float2*)tape_gb + hv;
        device T* yp = y + hv * D + row + loc;
        #if defined(QWEN4_PAIR_PREFETCH)
        constexpr int L=2;
        float2 betas[L];
        uint4 keys[L], queries[L];
        T inputs[L];
        _Pragma("clang loop unroll(full)")
        for(int i=0; i<L; ++i){
            betas[i]=gp[i*HV];
            keys[i]=*(const device uint4*)(tp + (3u*i+1u)*HV*D);
            queries[i]=*(const device uint4*)(tp + 3u*i*HV*D);
            inputs[i]=vp[i*3u*HV*D+loc];
        }
        #else
        float2 ngb = *gp;
        uint4 rk, rq;
        rk = *(const device uint4*)(tp + HV * D); rq = *(const device uint4*)tp;
        T nv = vp[loc];
        #endif
        auto reduce = [&](thread float* v) {
          // The first stage joins adjacent four-column partials locally.
          // Exchanges use the same butterfly for the state and output dots.
          const float even = v[0] + v[1], odd = v[2] + v[3];
        #if defined(QWEN4_GDN_EIGHT_ROWS)
          const float c0 = even + simd_shuffle_xor(odd, ushort(1));
          const float c1 = (v[4]+v[5]) + simd_shuffle_xor(v[6]+v[7], ushort(1));
          float z = c0 + simd_shuffle_xor(c1, ushort(2));
        #elif defined(QWEN4_GDN_PAIR_ROTATED)
          float z = even + simd_shuffle_xor(odd, ushort(1));
        #else
          float z = (loc ? odd : even) + simd_shuffle_xor(loc ? even : odd, ushort(1));
        #endif
          _Pragma("clang loop unroll(full)")
          for (int i = R; i < 16; i *= 2) z += simd_shuffle_xor(z, ushort(i));
          return z;
        };
        #if defined(QWEN4_GDN_EIGHT_ROWS)
        _Pragma("clang loop unroll_count(4)")
        #else
        _Pragma("clang loop unroll_count(8)")
        #endif
        for (int s = 0; s < S; ++s) {
        #if defined(QWEN4_PAIR_PREFETCH)
          const float2 gb_ = betas[0]; const float g_v = gb_.x, beta_v = gb_.y;
          const uint4 rk=keys[0],rq=queries[0];
          const T v_here=inputs[0];
        #else
          const float2 gb_ = ngb; const float g_v = gb_.x, beta_v = gb_.y;
          const T v_here = nv;
        #endif
          float4 k_vec[H], q_vec[H];
          k_vec[0] = float4(as_type<V>(rk.xy)); k_vec[1] = float4(as_type<V>(rk.zw));
          q_vec[0] = float4(as_type<V>(rq.xy)); q_vec[1] = float4(as_type<V>(rq.zw));
        #if !defined(QWEN4_PAIR_PREFETCH)
          if (S >= 24 || s + 1 < S) {
            const uint n = min(uint(s + 1), uint(S - 1));
            tp = tape + hv * D + 4 * H * cl + n * 3u * HV * D;
            vp = tape + (2 * HV + hv)*D + row + n * 3u * HV * D;
            gp = (const device float2*)tape_gb + hv + n * HV;
            ngb = *gp;
            rk = *(const device uint4*)(tp + HV * D); rq = *(const device uint4*)tp;
            nv = vp[loc];
          }
        #endif
          float kv_mem[R * H], out[R * H];
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < R * H; ++r) {
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
            state[r] *= g_v;
            const float s0 = fma(state[r][0], k_vec[r % H][0], 0.0f);
            const float3 prod3 = state[r].yzw * k_vec[r % H].yzw;
            const float c1 = prod3.x;
            const float s1 = s0 + c1;
            const float e1 = (s1 - s0) - c1;
            const float c2 = prod3.y - e1;
            const float s2 = s1 + c2;
            const float e2 = (s2 - s1) - c2;
            kv_mem[r] = s2 + (prod3.z - e2);
          }
          const float reduced = reduce(kv_mem);
          const float own = (static_cast<float>(v_here) - reduced) * beta_v;
          const float peer = simd_shuffle_xor(own, ushort(1));
        #if defined(QWEN4_GDN_EIGHT_ROWS)
          const float adjust[R] = {own, peer, simd_shuffle_xor(own, ushort(2)), simd_shuffle_xor(own, ushort(3))};
        #elif defined(QWEN4_GDN_PAIR_ROTATED)
          const float adjust[R] = {own, peer};
        #else
          float adjust[R];
          _Pragma("clang loop unroll(full)")
          for (uint j = 0; j < R; ++j) adjust[j] = j == loc ? own : peer;
        #endif
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < R * H; ++r) {
            state[r] += k_vec[r % H] * adjust[r / H];
          }
          // Finish the independent updates before projecting any
          // of them. Keep the original dot-product order within each row.
          _Pragma("clang loop unroll(full)")
          for (int r = 0; r < R * H; ++r) {
            float o_ = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int i = 0; i < 4; ++i) o_ += state[r][i] * q_vec[r % H][i];
            out[r] = o_;
          }
        #if defined(QWEN4_PAIR_PREFETCH)
          _Pragma("clang loop unroll(full)")
          for(int idx=0;idx+1<L;++idx){
              keys[idx]=keys[idx+1];queries[idx]=queries[idx+1];
              inputs[idx]=inputs[idx+1];betas[idx]=betas[idx+1];
          }
          const uint n=min(uint(s+L),uint(S-1));
          betas[L-1]=gp[n*HV];
          keys[L-1]=*(const device uint4*)(tp+(3u*n+1u)*HV*D);
          queries[L-1]=*(const device uint4*)(tp+3u*n*HV*D);
          inputs[L-1]=vp[3u*n*HV*D+loc];
        #endif
          const float mine = reduce(out);
        #if defined(QWEN4_PAIR_STORE)
          // Even and odd lanes produce neighboring BF16 values. One aligned
          // write per pair, after both lanes have rounded their own result.
          const ushort vout = as_type<ushort>(static_cast<T>(mine));
          const ushort adjacent = simd_shuffle_xor(vout, ushort(1));
          if (cl < R && (cl & 1u) == 0u) *(device ushort2*)yp = ushort2(vout, adjacent);
        #else
          if (cl < R) *yp = static_cast<T>(mine);
        #endif
          yp += HV * D;
        }
        device float* so = state_final + (hv * D + row) * D;
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < R * H; ++r) *(device float4*)(so + physical(uint(r)) * D + 4 * (cl * H + r % H)) = state[r];
        """
    private static let normSource = """
        using V = metal::vec<T, 4>;
        constexpr int HV = 32, D = 128;
        const uint lane = thread_index_in_simdgroup, hv = threadgroup_position_in_grid.y * 16u + simdgroup_index_in_threadgroup;
        { const uint norm_s = threadgroup_position_in_grid.z;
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
            const V vals = *(const device V*)(yr + (norm_s * HV + hv) * D + 4 * lane);
            float thread_x[4];
            float acc = 0;
            for (int i = 0; i < 4; ++i) {
              thread_x[i] = vals[i];
              acc += thread_x[i] * thread_x[i];
            }
            // One SIMD group owns the full 128-channel row.
            // It already holds the same sum in every lane.
            acc = simd_sum(acc);
            const float inv_mean = metal::precise::rsqrt(acc / D + eps[0]);
            V result;
            for (int i = 0; i < 4; ++i) {
              const T normed = w_pre[i] * static_cast<T>(thread_x[i] * inv_mean);
              result[i] = static_cast<T>(gate[i] * static_cast<float>(normed));
            }
            #ifdef QWEN4_GDN_NORM_PACK
            // Eight tokens and 32 channels per tile. Each lane owns two
            // adjacent pairs in the input and writes their matrix lane slots.
            const uint tok = norm_s & 7u;
            const uint tile = (norm_s/8u)*128u + hv*4u + (lane >> 3);
            const uint d = ((tok & 4u) << 2) | ((tok & 3u) << 1) | ((lane & 1u) << 3);
            const uint pos = (tile*32u + d)*4u + ((lane >> 1) & 3u);
            const uint2 packed = as_type<uint2>(result);
            y[pos] = packed.x;
            y[pos + 4u] = packed.y;
            #else
            *(device V*)(y + (norm_s * HV + hv) * D + 4 * lane) = result;
            #endif
            float s0 = 0.0f;
            for (int i = 0; i < 4; ++i) s0 += static_cast<float>(result[i]);
            // Move four rounded BF16s as two words. Keep the eight
            // additions in channel order in the even lane.
            const uint2 bits = as_type<uint2>(result);
            const uint2 other = simd_shuffle_down(bits, 1);
            if ((lane & 1u) == 0u) {
              const float4 values = float4(as_type<V>(other));
              const float v0 = values.x, v1 = values.y, v2 = values.z, v3 = values.w;
              s0 = (((s0 + v0) + v1) + v2) + v3;
              #ifdef QWEN4_GDN_NORM_PACK
              y_sums[(tile*8u+tok)*4u+((lane>>1)&3u)] = s0;
              #else
              y_sums[(norm_s * HV + hv) * (D / 8) + (lane >> 1u)] = s0;
              #endif
            }
          }
        }
        """
}
