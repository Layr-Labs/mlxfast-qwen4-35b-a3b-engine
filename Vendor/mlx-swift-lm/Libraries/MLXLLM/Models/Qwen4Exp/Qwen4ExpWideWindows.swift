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
        convState: MLXArray, ssm: MLXArray, checking: Bool = false, split: Bool? = nil,
        apart: Qwen4ExpGDNWideSplit.Channels? = nil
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
                gdn, qkv: qkv, z: z, a: a, b: b, convState: convState, ssm: ssm, qScale: qS, apart: apart)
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

extension Qwen35GatedDeltaNet {
    /// `projectInputs` of a wide window from three products (`Qwen4ExpAccelQ8.Plan.apart`), or nil. The wide step reads q, k and
    /// v from `channels`. `whole.qkv` joins them for whatever wants one array; nothing computes it while nobody reads it.
    func projectInputsApart(_ inputs: MLXArray, checking: Bool = false) -> (
        whole: (qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray), channels: Qwen4ExpGDNWideSplit.Channels
    )? {
        guard qkNormalization == .qwen4L2, keyDim == 2048, valueDim == 4096, numVHeads == 32, headVDim == 128,
            inputs.ndim == 3, Qwen4ExpAccelQ8.partWidths.contains(inputs.dim(1)),
            prepareFusedInputProjection(), let fused = Qwen4ExpGDNWideSplit.fusedInput(self),
            let (parts, late) = Qwen4ExpWideWindow.inputParts(fused, inputs, checking: checking), parts.count == 3
        else { return nil }
        let qk = parts[0][0..., 0..., 0 ..< 4096], v = parts[1], shape = [1, inputs.dim(1), numVHeads, headVDim]
        var lateZ: Qwen4ExpAccelQ8.Late?
        if let late { lateZ = { late($0)?.reshaped(shape) } }
        return (
            (
                concatenated([qk, v], axis: 2), parts[2].reshaped(shape),
                parts[0][0..., 0..., 4096 ..< 4128], parts[0][0..., 0..., 4128 ..< 4160]
            ), Qwen4ExpGDNWideSplit.Channels(qk: qk, v: v, lateZ: lateZ)
        )
    }
}

/// PR #650 (@spariev): wide step in 3 launches, tape prefetched a step ahead; per width only if
/// bit-exact and raced faster. Kill: `DARKBLOOM_QWEN4_GDN_WIDE_SPLIT=0`.
enum Qwen4ExpGDNWideSplit {
    /// What the steps read of an input projection made in parts. `lateZ`: z, recomputed beside the recurrence, which does not read it.
    struct Channels {
        let qk, v: MLXArray
        let lateZ: Qwen4ExpAccelQ8.Late?
    }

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

    /// The fused input projection of every layer, read once at load: the layer keeps it private. The layer is held too, so that
    /// its identity stays its own. `source`: the layer's own q, k, v weight, a view of the fused one. A layer that was given other
    /// weights, or fused them anew, has another array there and keeps the single product.
    nonisolated(unsafe) private static var fusedInputs =
        [ObjectIdentifier: (layer: Qwen35GatedDeltaNet, linear: Linear, source: MLXArray)]()
    static func fusedInput(_ gdn: Qwen35GatedDeltaNet) -> Linear? {
        guard let known = lock.withLock({ fusedInputs[ObjectIdentifier(gdn)] }),
            (gdn.inProjQKV as? QuantizedLinear)?.weight === known.source else { return nil }
        return known.linear
    }

    /// Load only, after the projections and the steps are chosen. The input projection in its parts and the step that reads them,
    /// on every layer against the present path: the four slices for each of `Qwen4ExpAccelQ8.probes`, and for two of them all the
    /// step's results. A width where any bit differs keeps the single product.
    static func prepareParts(_ layers: [Qwen35GatedDeltaNet]) {
        Qwen4ExpAccelQ8.serveParts([])
        lock.withLock { fusedInputs.removeAll() }
        guard Qwen4ExpAccelQ8.partsEnabled, !layers.isEmpty else { return }
        for gdn in layers where gdn.prepareFusedInputProjection() {
            guard let linear = Mirror(reflecting: gdn).children.first(where: { $0.label == "fusedInProj" })?.value as? Linear,
                let source = (gdn.inProjQKV as? QuantizedLinear)?.weight else { continue }
            lock.withLock { fusedInputs[ObjectIdentifier(gdn)] = (gdn, linear, source) }
        }
        Qwen4ExpSettledQ8.prepareInputs(layers.compactMap { fusedInput($0) })
        var passed = Set<Int>()
        for w in Qwen4ExpAccelQ8.partWidths where covers(w) && Qwen4ExpAccelQ8.plans(w, k: 2048, n: 12_352) {
            guard lock.withLock({ launches[w]?.0.apart != nil }) else {
                Qwen4ExpWideWindows.report("gdn input parts \(w)", "off: no tape kernel for two arrays")
                continue
            }
            var note = ""
            func compare() -> Bool { (try? withError { error -> Bool in
                let xs = Qwen4ExpAccelQ8.probes(w: w, k: 2048)
                let conv = (MLXRandom.normal([1, 3, 8192], key: MLXRandom.key(0x5752_5100)) * 0.1).asType(.bfloat16)
                let state = (MLXRandom.normal([1, 32, 128, 128], key: MLXRandom.key(0x5752_6100)) * 0.05).asType(.float32)
                try checkedEval(xs + [conv, state])
                for (i, gdn) in layers.enumerated() {
                    for (j, x) in xs.enumerated() {
                        let (one, three) = Qwen4ExpWideWindow.$rows.withValue(w) {
                            (gdn.projectInputs(x, B: 1, S: w), gdn.projectInputsApart(x, checking: true))
                        }
                        guard let three else { note = ", layer \(i): no parts"; return false }
                        var want = [one.qkv, one.z, one.b, one.a], got = [three.whole.qkv, three.whole.z, three.whole.b, three.whole.a]
                        if j < 2 {
                            func step(_ p: Qwen35GatedDeltaNet.PairedProjection, _ apart: Channels?) -> [MLXArray] {
                                guard let r = Qwen4ExpGDNDeferred.wideStep(
                                    gdn, qkv: p.qkv, z: p.z, a: p.a, b: p.b, convState: conv, ssm: state, checking: true, split: true, apart: apart)
                                else { return [] }
                                // Every kept prefix of the convolution rows on the first layer, four on the others.
                                let kept = i == 0 ? [r.step.convStack] : [1, 2, 3, w - 1].compactMap { r.step.replayConv?.prefix($0) }
                                return [r.step.normed, r.step.storedConv, r.step.stateFinal, r.step.tape, r.step.tapeGB, r.normedSums] + kept
                            }
                            let a = step(one, nil), b = step(three.whole, three.channels)
                            guard a.count >= 6, a.count == b.count else { note = ", layer \(i): no step"; return false }
                            want += a; got += b
                        }
                        try error.check()
                        guard try Qwen4ExpWideWindows.bitEqual(want, got) else { note = ", layer \(i) input \(j) differs"; return false }
                    }
                }
                return true
            }) ?? false }
            var same = compare()
            if !same, Qwen4ExpSettledQ8.dropInput(w) {
                Qwen4ExpWideWindows.report("gdn input parts \(w)", "settled form dropped\(note)")
                note = ""
                same = compare()
            }
            if same { passed.insert(w) }
            Qwen4ExpWideWindows.report("gdn input parts \(w)", same ? "bit-exact on \(layers.count) layers, used" : "MISMATCH, off\(note)")
        }
        Qwen4ExpAccelQ8.serveParts(passed)
        chooseOut(layers)
    }

    /// Load only. The output projection, timed on the steps' own results with their sums given, four layers one after the other.
    /// The attention's output projection has the same shape and is served with it.
    private static func chooseOut(_ layers: [Qwen35GatedDeltaNet]) {
        for w in Qwen4ExpAccelQ8.partWidths where covers(w) && Qwen4ExpAccelQ8.plans(w, k: 4096, n: 2048) {
            let x = Qwen4ExpAccelQ8.probes(w: w, k: 2048)[0]
            let conv = (MLXRandom.normal([1, 3, 8192], key: MLXRandom.key(0x5752_5100)) * 0.1).asType(.bfloat16)
            let state = (MLXRandom.normal([1, 32, 128, 128], key: MLXRandom.key(0x5752_6100)) * 0.05).asType(.float32)
            Qwen4ExpWideWindow.$rows.withValue(w) {
                var cases = [(gdn: Qwen35GatedDeltaNet, normed: MLXArray, sums: MLXArray)]()
                for i in 0 ..< min(8, layers.count) {
                    let gdn = layers[i * layers.count / min(8, layers.count)], v = gdn.projectInputs(x, B: 1, S: w)
                    guard let r = Qwen4ExpGDNDeferred.wideStep(
                        gdn, qkv: v.qkv, z: v.z, a: v.a, b: v.b, convState: conv, ssm: state, checking: true, split: true) else { return }
                    cases.append((gdn, r.step.normed.reshaped(1, w, -1), r.normedSums))
                }
                guard (try? checkedEval(cases.flatMap { [$0.normed, $0.sums] })) != nil else { return }
                var last: MLXArray?
                Qwen4ExpAccelQ8.chooseOut(w, outputs: 4) { t in
                    if t == 0 { last = nil }
                    var made = [MLXArray]()
                    for j in 0 ..< 4 {
                        let c = cases[(4 * t + j) % cases.count]
                        guard let y = Qwen4ExpWideWindow.applyWideQ8(
                            c.gdn.outProj, last.map { c.normed + $0 } ?? c.normed, plain: true, sums: c.sums) else { return [] }
                        last = Qwen4ExpAccelQ8.link(after: y)
                        made.append(y)
                    }
                    return made
                }
            }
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
    private static let rollingApart = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_rolling_rows_apart",
        inputNames: ["qkv", "ga", "gb", "st", "cw", "alog", "dtb", "qs", "vv"],
        outputNames: ["conv_stack", "tape", "tape_gb"], source: rollingSource,
        header: header + "\n#define QWEN4_GDN_APART 1\n", ensureRowContiguous: false)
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
    /// `DARKBLOOM_QWEN4_GDN_WIDE_SG8` (on by default; `0` off; `u8` unrolls by 8): the rotated pair on eight SIMD
    /// groups per threadgroup at 24, 104 and 128 rows (four rows each; four threadgroups per head cover the 128 rows),
    /// its step loop unrolled by 4. Its source is `pairSource` with exactly those two lines replaced: every FP
    /// operation and its order are the rotated pair's. Nil when either line is not there exactly once.
    static let wideSG8Unroll: Int? = {
        let r = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_WIDE_SG8"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if ["0", "off", "false", "no"].contains(r) { return nil }
        return r == "u8" ? 8 : 4
    }()
    private static let rotatedPairSG8: MLXFast.MLXFastKernel? = {
        guard let unroll = wideSG8Unroll else { return nil }
        let row = "const uint row = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u + part * R;"
        let loop = "_Pragma(\"clang loop unroll_count(8)\")"
        guard pairSource.components(separatedBy: row).count == 2, pairSource.components(separatedBy: loop).count == 2
        else { return nil }
        let source = pairSource
            .replacingOccurrences(of: row, with: row.replacingOccurrences(of: "* 2u +", with: "* 8u +"))
            .replacingOccurrences(of: loop, with: "_Pragma(\"clang loop unroll_count(\(unroll))\")")
        return MLXFast.metalKernel(
            name: "qwen4_gdn_wide_rotated_pair_sg8_u\(unroll)",
            inputNames: ["state_in", "tape", "tape_gb"],
            outputNames: ["y", "state_final"], source: source,
            header: header + "\n#define QWEN4_GDN_PAIR_ROTATED 1\n",
            ensureRowContiguous: true)
    }()
    private static let rotatedPair = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_rotated_pair",
        inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: pairSource,
        header: header + "\n#define QWEN4_GDN_PAIR_ROTATED 1\n",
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
    private typealias Launch = MLXFast.MLXFastKernel.Launch
    private struct Produce {
        let run: Launch
        let width: Int
        var finalOnly: Bool = false
        /// `run` with q and k in the first input and v in one more, the last.
        var apart: Launch? = nil

        func callAsFunction(_ inputs: [MLXArray], v: MLXArray? = nil) -> [MLXArray] {
            let output: [MLXArray] = if let v, let apart { apart(inputs + [v]) } else { run(inputs) }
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
                var best = original, bestChunk = 0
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
                    if win { (best, bestChunk) = (candidate, chunk) }
                }
                if bestChunk > 0, Qwen4ExpAccelQ8.partsEnabled, Qwen4ExpAccelQ8.partWidths.contains(w) {
                    var trial = best
                    trial.apart = rollingApart.prepare(
                        template: [("T", DType.bfloat16), ("S", w), ("CHUNK", bestChunk),
                            ("FINAL_ONLY", best.finalOnly ? 1 : 0)],
                        grid: (32, 65, w / bestChunk), threadGroup: (32, 1, 1),
                        outputShapes: [[1, best.finalOnly ? 3 : w + 2, 8192], [1, w, 3, 32, 128], [1, w, 32, 2]],
                        outputDTypes: [.bfloat16, .bfloat16, .float32])
                    let want = best(inputs)
                    let got = trial([inputs[0][0..., 0..., 0 ..< 4096]] + inputs[1...], v: contiguous(inputs[0][0..., 0..., 4096...]))
                    try error.check()
                    if try Qwen4ExpWideWindows.bitEqual(want, got) { best = trial }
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
            // The SG8 rotated pair (`rotatedPairSG8`) races last, against whatever this stage serves at each exit:
            // bit for bit (y and the FP32 state), then the same 22-trial race. Off or lost: nothing changes.
            func raceSG8(_ incumbent: Launch) throws {
                guard w == 24 || w == 104 || w == 128, let sg8 = rotatedPairSG8 else { return }
                let won = try withError { error -> Launch? in
                    let rows = makeTape(inputs)
                    guard rows.count == 3 else { return nil }
                    let args = [state, rows[1], rows[2]]
                    let trial = sg8.prepare(
                        template: [("T", DType.bfloat16), ("S", w)],
                        grid: (32, 32, 32), threadGroup: (32, 8, 1),
                        outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]],
                        outputDTypes: [.bfloat16, .float32])
                    let reference = incumbent(args), got = trial(args)
                    try error.check()
                    let same = reference.count == 2 && got.count == 2
                        ? try Qwen4ExpWideWindows.bitEqual(reference, got) : false
                    var wins = false
                    if same {
                        wins = try Qwen4ExpKernelChoice.preferAlternative(
                            "gdn rotated sg8 pair rows=\(w)", outputs: 8,
                            timeGraphConstruction: false, trials: 22, cutoff: 0.985
                        ) { alt, _ in
                            let run = alt ? trial : incumbent
                            return run(args) + run(args) + run(args) + run(args)
                        }
                        try error.check()
                    }
                    Qwen4ExpWideWindows.report(
                        "gdn rotated sg8 rows=\(w)",
                        same ? (wins ? "served (u\(wideSG8Unroll ?? 0))" : "kept incumbent") : "MISMATCH, kept incumbent")
                    return wins ? trial : nil
                }
                if let won { lock.withLock { launches[w] = (makeTape, won, normalize) } }
            }
            let opening = w <= 24
            guard (opening && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_OPENING_PAIR"))
                || (w >= 64 && Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_ROTATE_PAIR"))
            else { try raceSG8(faster ?? original); return }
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
            guard w == 24 || w == 104 || w == 128,
                Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_PAIR_STORE")
            else { try raceSG8(pick ?? prior); return }
            let active = pick ?? prior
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
            if let stored { lock.withLock { launches[w] = (makeTape, stored, normalize) } }
            try raceSG8(stored ?? active)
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
        convState: MLXArray, ssm: MLXArray, qScale: MLXArray, apart: Channels? = nil
    ) -> (step: Qwen4ExpGDNDeferred.Step, normedSums: MLXArray) {
        let (p, r, n) = launch(qkv.dim(1))
        let two = p.apart == nil ? nil : apart
        let rows = p([two?.qk ?? qkv, a, b, convState, gdn.conv1d.weight, gdn.aLog, gdn.dtBias, qScale.reshaped([1])], v: two?.v)
        let state = r([ssm, rows[1], rows[2]])
        // z's recompute right behind the recurrence's launch and in its group: only the norm reads either.
        let gated = two?.lateZ?([state[0]]) ?? z
        let given = [state[0], gated, gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)]
        let joined = lock.withLock { normsWithRows[qkv.dim(1)] }.map { $0(given) } ?? []
        let out = joined.count == 6 ? [joined[0], joined[4].reshaped([-1])] : n(given)
        let history = p.finalOnly
            ? Qwen4ExpGDNDeferred.ConvReplay(previous: convState, projected: two?.qk ?? qkv, rest: two?.v) : nil
        return (.init(normed: out[0], storedConv: rows[0], stateFinal: state[1], tape: rows[1],
                      tapeGB: rows[2], replayConv: history, projectionRows: joined.count == 6 ? Array(joined[1...]) : []), out[1])
    }

    // MARK: The norm with the projection's rows pass

    /// `DARKBLOOM_QWEN4_GDN_NORM_ROWS=24,104,128`: at these widths the norm's launch makes the rows pass of the settled output projection too
    /// (`Qwen4ExpSettledQ8.Plan.rows`): a SIMD group holds a head's 128 values, two groups of the pass, and forms the octet sums anyway. A launch
    /// and a barrier less in every recurrent layer. Default: none.
    private static let normRowsWidths = Set((Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_GDN_NORM_ROWS"] ?? "104,128").split(separator: ",")
        .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })
    nonisolated(unsafe) private static var normsWithRows = [Int: Launch]()

    /// After the settled projections are chosen. Serves once every layer gives the bits of the two launches, for branches of several sizes.
    static func prepareNormRows(_ layers: [Qwen35GatedDeltaNet]) {
        lock.withLock { normsWithRows.removeAll() }
        guard !layers.isEmpty else { return }
        for w in [24, 104, 128] where normRowsWidths.contains(w) && covers(w) {
            guard let made = Qwen4ExpSettledQ8.outputRows(w), let launch = normWithRows(w, made.source, made.template, made.rows, made.groups, made.factors) else {
                Qwen4ExpWideWindows.report("gdn norm with rows \(w)", "off: no settled output, or its text has changed"); continue
            }
            let plain = self.launch(w).2
            var note = "a launch failed"
            let same = (try? withError { fault -> Bool in
                for (i, gdn) in layers.enumerated() {
                    for j in 0 ..< 3 {
                        let key = UInt64(0x474E_5200 + w * 1024 + i * 4 + j)
                        var y: MLXArray = MLXRandom.normal([1, w, 32, 128], key: MLXRandom.key(key)) * Float([0.05, 1, 30][j])
                        // Heads of zeros, and values of very different sizes.
                        if j > 0 { y = y * exp(MLXRandom.normal([1, w, 32, 128], key: MLXRandom.key(key + 0x1000_0000)) * Float(j == 1 ? 1 : 4)) }
                        if j == 2 { y = which(MLXRandom.uniform(0.0 ..< 1.0, [1, w, 32, 1], key: MLXRandom.key(key + 0x2000_0000)) .< Float(0.1), Float(0), y) }
                        let z: MLXArray = MLXRandom.normal([1, w, 32, 128], key: MLXRandom.key(key + 0x3000_0000)) * Float([1, 4, 12][j])
                        let given = [y.asType(.bfloat16), z.asType(.bfloat16), gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)]
                        let two = plain(given), got = launch(given)
                        guard two.count == 2, got.count == 6 else { return false }
                        let want = [two[0]] + made.pass([two[0].reshaped([1, w, 4096])])
                        guard want.count == 6, try Qwen4ExpWideWindows.bitEqual(want, got) else { note = "layer \(i) input \(j) differs"; return false }
                    }
                    try fault.check()
                }
                return true
            }) ?? false
            if same { lock.withLock { normsWithRows[w] = launch } }
            Qwen4ExpWideWindows.report("gdn norm with rows \(w)", same ? "bit-exact on \(layers.count) layers, serves" : "\(note), not used")
        }
    }

    /// `rowsText` over the norm's own output. There a lane has an octet; here two lanes have it, the even one writes.
    private static func normWithRows(
        _ w: Int, _ rowsText: String, _ template: [(String, any KernelTemplateArg)], _ rows: Int, _ groups: Int, _ factors: Int
    ) -> Launch? {
        guard let sums = normSource.range(of: "float s0 = 0.0f;"), let start = normSource.range(of: "{ const uint norm_s"),
            let store = normSource.range(of: "*(device V*)(y + (norm_s * HV + hv) * D + 4 * lane) = result;"), store.upperBound < sums.lowerBound,
            let whole = edited(rowsText, [
                ("""
                const uint lane = thread_index_in_simdgroup;
                const uint j = thread_position_in_grid.x, m = thread_position_in_grid.y, i = j >> 5u, g = j >> 3u, o = j & 7u;
                """, """
                const uint j = hv * 16u + (lane >> 1u), m = threadgroup_position_in_grid.z, i = j >> 5u, g = j >> 3u, o = j & 7u;
                const bool writes = (lane & 1u) == 0u;
                """),
                ("const uint4 raw = m < uint(W) ? *(const device uint4*)(x + m * uint(K) + j * 8u) : uint4(0u);",
                 "const uint2 its = simd_shuffle_xor(own, 1); const uint4 raw = writes ? uint4(own, its) : uint4(its, own);"),
                ("*(device uint4*)(xp +", "if (writes) *(device uint4*)(xp +"),
                ("if (m < uint(W)) sp[", "if (writes && m < uint(W)) sp["),
                ("#define SUM8(v) v += simd_shuffle_xor(v, 1); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4);",
                 "#define SUM8(v) v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 8);"),
                ("#define LOW8(v) v = min(v, simd_shuffle_xor(v, 1)); v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4));",
                 "#define LOW8(v) v = min(v, simd_shuffle_xor(v, 2)); v = min(v, simd_shuffle_xor(v, 4)); v = min(v, simd_shuffle_xor(v, 8));"),
                ("half_mass += simd_shuffle_xor(half_mass, 1);\nhalf_mass += simd_shuffle_xor(half_mass, 2);",
                 "half_mass += simd_shuffle_xor(half_mass, 2);\nhalf_mass += simd_shuffle_xor(half_mass, 4);"),
                ("for (ushort i = 8; i < 8 * JOIN; i *= 2)", "for (ushort i = 16; i < 16 * JOIN; i *= 2)"),
                ("if (o == 0u) {", "if (writes && o == 0u) {"),
                ("const bool odd = simd_any(!inside);\nif (lane == 0u) wild[m * uint(K / 256) + i] = odd ? 1 : 0;", """
                // 256 columns are two heads, two SIMD groups.
                const bool odd = simd_any(!inside);
                threadgroup bool strange[16];
                if (lane == 0u) strange[hv & 15u] = odd;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u && (hv & 1u) == 0u) wild[m * uint(K / 256) + i] = strange[hv & 15u] || strange[(hv & 15u) + 1u] ? 1 : 0;
                """),
            ])
        else { return nil }
        // The norm up to its result, for the rows there are; the rows that fill the last block are zeros.
        let source = String(normSource[..<start.lowerBound]) + "uint2 own = uint2(0u);\nif (threadgroup_position_in_grid.z < uint(W))\n"
            + String(normSource[start.lowerBound ..< store.upperBound]) + "\nown = as_type<uint2>(result);\n}\n}\n" + whole
        return MLXFast.metalKernel(
            name: "qwen4_gdn_wide_norm_rows", inputNames: ["yr", "zg", "nw", "eps"], outputNames: ["y", "xp", "gx", "lim", "sp", "wild"],
            source: source, header: header, ensureRowContiguous: false
        ).prepare(
            template: [("T", DType.bfloat16)] + template, grid: (32, 32, rows), threadGroup: (32, 16, 1),
            outputShapes: [[1, w, 32, 128], [rows * 4096], [rows * groups], [rows * factors], [w, 512], [rows, 16]],
            outputDTypes: [.bfloat16, .bfloat16, .float32, .bfloat16, .float32, .uint8])
    }
    private static func edited(_ text: String, _ edits: [(String, String)]) -> String? { Qwen4ExpWideWindows.edited(text, edits) }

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
        #if defined(QWEN4_GDN_APART)
        // q and k in one array, v in another.
        const device T* from_x = which == 2 ? vv : qkv;
        const uint channel_x = which == 2 ? channel - 2 * HK * D : channel;
        const int64_t row_x = which == 2 ? vv_strides[1] : qkv_strides[1], gap_x = which == 2 ? vv_strides[2] : qkv_strides[2];
        #else
        const device T* from_x = qkv;
        const uint channel_x = channel;
        const int64_t row_x = qkv_strides[1], gap_x = qkv_strides[2];
        #endif
        V rows[4], weights[4];
        for (int i = 0; i < 4; ++i) {
          weights[i] = qwen4_gdn_read4(cw + (channel + uint(i)) * cw_strides[0], cw_strides[1]);
        }
        for (int j = 0; j < 3; ++j) {
          const int from = first + j;
          rows[j] = from < 3
            ? qwen4_gdn_read4(st + from * st_strides[1] + channel * st_strides[2], st_strides[2])
            : qwen4_gdn_read4(from_x + (from - 3) * row_x + channel_x * gap_x, gap_x);
        }
        for (int s = first; s < first + CHUNK; ++s) {
          rows[3] = qwen4_gdn_read4(from_x + s * row_x + channel_x * gap_x, gap_x);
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
        // Each half of the SIMD group owns two rows. A lane keeps
        // consecutive four-column blocks of each row, in pairs.
        constexpr int HV = 32, D = 128, R = 2, H = 2;
        using V = metal::vec<T, 4>;
        const uint lane = thread_index_in_simdgroup, hv = threadgroup_position_in_grid.z;
        const uint cl = lane & 15u, part = lane / 16u;
        #if defined(QWEN4_PAIR_PREFETCH)
        const uint row = (threadgroup_position_in_grid.y * 1u + simdgroup_index_in_threadgroup) * 4u + part * R;
        #else
        const uint row = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u + part * R;
        #endif
        const uint loc = cl & 1u;
        const device float* sp = state_in + (hv * D + row) * D;
        // In the rotated version, registers 0 and 1 always hold the row
        // whose correction this lane owns. Registers 2 and 3 belong to
        // the neighbor. Move the swap outside the recurrence.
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
          // First add adjacent four-column partials, then share
          // both rows' next exchange between even and odd lanes.
          const float even = v[0] + v[1], odd = v[2] + v[3];
        #if defined(QWEN4_GDN_PAIR_ROTATED)
          float z = even + simd_shuffle_xor(odd, ushort(1));
        #else
          float z = (loc ? odd : even) + simd_shuffle_xor(loc ? even : odd, ushort(1));
        #endif
          _Pragma("clang loop unroll(full)")
          for (int i = 2; i < 16; i *= 2) z += simd_shuffle_xor(z, ushort(i));
          return z;
        };
        _Pragma("clang loop unroll_count(8)")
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
        #if defined(QWEN4_GDN_PAIR_ROTATED)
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
          // Finish the four independent updates before projecting any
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
          if (cl == 0) *(device ushort2*)yp = ushort2(vout, adjacent);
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
            *(device V*)(y + (norm_s * HV + hv) * D + 4 * lane) = result;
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
              y_sums[(norm_s * HV + hv) * (D / 8) + (lane >> 1u)] = s0;
            }
          }
        }
        """
}
