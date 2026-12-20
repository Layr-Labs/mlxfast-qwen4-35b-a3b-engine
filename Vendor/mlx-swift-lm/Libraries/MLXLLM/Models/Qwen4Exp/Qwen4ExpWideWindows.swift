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
                         convStack: concatenated(steps.map(\.convStack), axis: 1), stateFinal: st,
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
        return (Step(normed: o[0], convStack: o[1], stateFinal: o[2], tape: o[3], tapeGB: o[4]), o[5])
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
                    if i == 0 { raceCase = [qkv, z, a, b, cv, st] }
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
            if split, ok {
                Qwen4ExpGDNWideSplit.tuneRecurrence(gdn, width: rows)
            }
            // Bit-exact is not enough: race it per width (32c: slower at W32). A width above 32 that is
            // not a multiple of it has no stock wide step to race, so its check alone decides.
            let c = raceCase, faster = !split || !ok || alone ? ok : ((try? withError { _ in try Qwen4ExpKernelChoice.preferAlternative(
                "gdn wide split rows=\(rows)", outputs: 6, timeGraphConstruction: false, trials: 12, cutoff: 0.985) { alt, _ in
                guard c.count == 6, let r = wideStep(gdn, qkv: c[0], z: c[1], a: c[2], b: c[3], convState: c[4], ssm: c[5],
                    checking: true, split: alt) else { return [] }
                return [r.step.normed, r.step.convStack, r.step.stateFinal, r.step.tape, r.step.tapeGB, r.normedSums]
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
    static func publish(_ r: Set<Int>) { lock.withLock { rows = r } }

    private static let header = Qwen4ExpGDNPackedWindow.header
        + (Qwen4ExpLaneSums.on("gdn") ? "" : Qwen4ExpLaneSums.header)
    private static let producer = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_split_rows",
        inputNames: ["qkv", "ga", "gb", "st", "cw", "alog", "dtb", "qs"],
        outputNames: ["conv_stack", "tape", "tape_gb"], source: producerSource, header: header,
        ensureRowContiguous: false)
    private static let recurrence = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_split_state", inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: recurrenceSource, header: header,
        ensureRowContiguous: true)
    private static let recurrenceSG = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_split_state_sg", inputNames: ["state_in", "tape", "tape_gb"],
        outputNames: ["y", "state_final"], source: recurrenceSGSource, header: header,
        ensureRowContiguous: true)
    private static let norm = MLXFast.metalKernel(
        name: "qwen4_gdn_wide_split_norm", inputNames: ["yr", "zg", "nw", "eps"],
        outputNames: ["y", "y_sums"], source: normSource, header: header,
        ensureRowContiguous: false)
    private typealias Launch = MLXFast.MLXFastKernel.Launch
    nonisolated(unsafe) private static var launches: [Int: (Launch, Launch, Launch)] = [:]

    private static func launch(_ w: Int) -> (Launch, Launch, Launch) {
        lock.withLock {
            if let c = launches[w] { return c }
            let t: [(String, any KernelTemplateArg)] = [("T", DType.bfloat16), ("S", w)]
            let c = (
                producer.prepare(
                    template: t, grid: (32, 65, w), threadGroup: (32, 1, 1),
                    outputShapes: [[1, w, 3, 8192], [1, w, 3, 32, 128], [1, w, 32, 2]],
                    outputDTypes: [.bfloat16, .bfloat16, .float32]),
                recurrence.prepare(
                    template: t, grid: (32, 32, 32), threadGroup: (32, 2, 1),
                    outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]], outputDTypes: [.bfloat16, .float32]),
                norm.prepare(
                    template: t, grid: (32, 32, w), threadGroup: (32, 1, 1),
                    outputShapes: [[1, w, 32, 128], [w * 512]], outputDTypes: [.bfloat16, .float32])
            )
            launches[w] = c
            return c
        }
    }

    static func tuneRecurrence(_ gdn: Qwen35GatedDeltaNet, width w: Int) {
        guard enabled, Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_WIDE_TUNE") else { return }
        let qS = Qwen35DecodeFusions.qkScales(headDim: gdn.headKDim, dtype: .bfloat16).k.reshaped([1])
        let cw = gdn.conv1d.weight, alog = gdn.aLog, dtb = gdn.dtBias
        let cur = launch(w)
        let probes: [(MLXArray, MLXArray, MLXArray)] = (0 ..< 16).compactMap { i in
            func rnd(_ sh: [Int], _ k: Int, _ f: Float) -> MLXArray {
                MLXRandom.normal(sh, key: MLXRandom.key(UInt64(0x5755_0000 + w * 256 + i * 16 + k))) * f
            }
            let qkv = rnd([1, w, 8192], 1, 1.0).asType(.bfloat16)
            let a = rnd([1, w, 32], 2, 1.0).asType(.bfloat16)
            let b = rnd([1, w, 32], 3, 1.0).asType(.bfloat16)
            let cv = rnd([1, 3, 8192], 4, 1.0).asType(.bfloat16)
            let st = rnd([1, 32, 128, 128], 5, 0.1).asType(.float32)
            let o = cur.0([qkv, a, b, cv, cw, alog, dtb, qS])
            guard o.count == 3 else { return nil }
            eval([st, o[1], o[2]])
            return (st, o[1], o[2])
        }
        guard probes.count == 16 else { return }
        func coldRatio(_ runA: () -> [MLXArray], _ runB: () -> [MLXArray]) -> Double {
            eval(runA()); eval(runB())
            var rs = [Double]()
            for tr in 0 ..< 9 {
                let bFirst = tr % 2 == 1
                let t0 = DispatchTime.now().uptimeNanoseconds
                eval(bFirst ? runB() : runA())
                let t1 = DispatchTime.now().uptimeNanoseconds
                eval(bFirst ? runA() : runB())
                let t2 = DispatchTime.now().uptimeNanoseconds
                let dtA = Double(bFirst ? (t2 - t1) : (t1 - t0))
                let dtB = Double(bFirst ? (t1 - t0) : (t2 - t1))
                if dtA > 0 { rs.append(dtB / dtA) }
            }
            rs.sort()
            return rs.isEmpty ? 1.0 : rs[rs.count / 2]
        }
        let t: [(String, any KernelTemplateArg)] = [("T", DType.bfloat16), ("S", w)]
        var bestR = cur.1, bestRatio = 1.0, bestSG = 2
        var tags = [String]()
        for sg in [4, 8] {
            let candR = recurrenceSG.prepare(
                template: t + [("SG", sg)], grid: (32, 32, 32), threadGroup: (32, sg, 1),
                outputShapes: [[1, w, 32, 128], [1, 32, 128, 128]], outputDTypes: [.bfloat16, .float32])
            let exact = (try? withError { _ in
                for p in probes.prefix(3) {
                    let a = cur.1([p.0, p.1, p.2]), b = candR([p.0, p.1, p.2])
                    guard try Qwen4ExpWideWindows.bitEqual(a, b) else { return false }
                }
                return true
            }) ?? false
            if !exact {
                tags.append("sg\(sg)=MISMATCH")
                continue
            }
            let r = coldRatio(
                { probes.flatMap { cur.1([$0.0, $0.1, $0.2]) } },
                { probes.flatMap { candR([$0.0, $0.1, $0.2]) } })
            tags.append(String(format: "sg%d=%.4f", sg, r))
            if r < bestRatio && r < 0.98 {
                bestRatio = r; bestR = candR; bestSG = sg
            }
        }
        if bestSG > 2 {
            lock.withLock { launches[w] = (cur.0, bestR, cur.2) }
        }
        Qwen4ExpWideWindows.report(
            "gdn wide split rec \(w)",
            "\(tags.joined(separator: " ")) -> sg\(bestSG)")
    }

    /// The caller has checked shapes and dtypes (`wideStep`).
    static func step(
        _ gdn: Qwen35GatedDeltaNet, qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray,
        convState: MLXArray, ssm: MLXArray, qScale: MLXArray
    ) -> (step: Qwen4ExpGDNDeferred.Step, normedSums: MLXArray) {
        let (p, r, n) = launch(qkv.dim(1))
        let rows = p([qkv, a, b, convState, gdn.conv1d.weight, gdn.aLog, gdn.dtBias, qScale.reshaped([1])])
        let state = r([ssm, rows[1], rows[2]])
        let out = n([state[0], z, gdn.norm.weight, ResidualRMSNorm.Constants.shared.epsilon(gdn.norm.eps)])
        return (.init(normed: out[0], convStack: rows[0], stateFinal: state[1], tape: rows[1], tapeGB: rows[2]), out[1])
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
    // Expose the independent rows while retaining the parent's time-loop prefetch.
    private static let unroll =
        Qwen4ExpPrefillMoE.flag("DARKBLOOM_QWEN4_GDN_WIDE_UNROLL")
        ? #"_Pragma("clang loop unroll(full)")"# : ""
    private static let recurrenceSource = """
        constexpr int HV = 32;
        constexpr int D = 128; using V = metal::vec<T, 4>;
        // Two SIMD groups update adjacent sets of four independent value rows.
        const uint lane = thread_index_in_simdgroup, hv = threadgroup_position_in_grid.z;
        const uint row = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u;
        const device float* sp = state_in + (hv * D + row) * D;
        float state[4][4];
        { const float4 v4 = *(const device float4*)(sp + 0 * D + 4 * lane); state[0][0] = v4[0];state[0][1] = v4[1];state[0][2] = v4[2];state[0][3] = v4[3]; }
        { const float4 v4 = *(const device float4*)(sp + 1 * D + 4 * lane); state[1][0] = v4[0];state[1][1] = v4[1];state[1][2] = v4[2];state[1][3] = v4[3]; }
        { const float4 v4 = *(const device float4*)(sp + 2 * D + 4 * lane); state[2][0] = v4[0];state[2][1] = v4[1];state[2][2] = v4[2];state[2][3] = v4[3]; }
        { const float4 v4 = *(const device float4*)(sp + 3 * D + 4 * lane); state[3][0] = v4[0];state[3][1] = v4[1];state[3][2] = v4[2];state[3][3] = v4[3]; }
        const device T* tp = tape + hv * D + 4 * lane;
        const device T* vp = tape + (2 * HV + hv) * D + row;
        const device float2* gp = (const device float2*)tape_gb + hv;
        device T* yp = y + hv * D + row + lane;
        float2 ngb = *gp; float4 nk = float4(*(const device V*)(tp + HV * D)), nq = float4(*(const device V*)tp); V nv = *(const device V*)vp;
        _Pragma("clang loop unroll_count(8)")
        for (int s = 0; s < S; ++s) {
          const float2 gb_ = ngb; const float g_v = gb_.x, beta_v = gb_.y;
          const float4 k_vec = nk, q_vec = nq;
          const V v_vec0 = nv;
          if (s + 1 < S) {
            tp += 3 * HV * D; vp += 3 * HV * D; gp += HV;
            ngb = *gp; nk = float4(*(const device V*)(tp + HV * D));
            nq = float4(*(const device V*)tp); nv = *(const device V*)vp;
          }
          float kv_mem[4], out[4];
          \(unroll)
          for (int r = 0; r < 4; ++r) {
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
            \(unroll)
            for (int i = 0; i < 4; ++i) state[r][i] = state[r][i] * g_v;
            const float s0 = fma(state[r][0], k_vec[0], 0.0f);
            const float c1 = state[r][1] * k_vec[1];
            const float s1 = s0 + c1;
            const float e1 = (s1 - s0) - c1;
            const float c2 = state[r][2] * k_vec[2] - e1;
            const float s2 = s1 + c2;
            const float e2 = (s2 - s1) - c2;
            kv_mem[r] = s2 + (state[r][3] * k_vec[3] - e2);
          }
          qwen4_all_sum4(kv_mem + 0, lane);
          \(unroll)
          for (int r = 0; r < 4; ++r) {
            const float delta = (static_cast<float>(v_vec0[r]) - kv_mem[0 + r]) * beta_v;
            float o_ = 0.0f;
            \(unroll)
            for (int i = 0; i < 4; ++i) { state[0 + r][i] = state[0 + r][i] + k_vec[i] * delta; o_ += state[0 + r][i] * q_vec[i]; }
            out[0 + r] = o_;
          }
          const float mine = qwen4_lane_sum<4>(out, lane);
          if (lane < 4u) *yp = static_cast<T>(mine);
          yp += HV * D;
        }
        device float* so = state_final + (hv * D + row) * D;
        \(unroll)
        for (int r = 0; r < 4; ++r) *(device float4*)(so + r * D + 4 * lane) = float4(state[r][0], state[r][1], state[r][2], state[r][3]);
        """
    private static let recurrenceSGSource: String = {
        recurrenceSource.replacingOccurrences(
            of: "const uint row = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u;",
            with: "const uint row = (threadgroup_position_in_grid.y * uint(SG) + simdgroup_index_in_threadgroup) * 4u;")
    }()
    private static let normSource = """
        using V = metal::vec<T, 4>;
        constexpr int HV = 32, D = 128;
        const uint lane = thread_index_in_simdgroup, hv = threadgroup_position_in_grid.y;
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
            acc = simd_sum(acc);
            acc = simd_sum(lane == 0 ? acc : 0.0f);
            const float inv_mean = metal::precise::rsqrt(acc / D + eps[0]);
            V result;
            for (int i = 0; i < 4; ++i) {
              const T normed = w_pre[i] * static_cast<T>(thread_x[i] * inv_mean);
              result[i] = static_cast<T>(gate[i] * static_cast<float>(normed));
            }
            *(device V*)(y + (norm_s * HV + hv) * D + 4 * lane) = result;
            float s0 = 0.0f;
            for (int i = 0; i < 4; ++i) s0 += static_cast<float>(result[i]);
            const float v0 = simd_shuffle_down(static_cast<float>(result[0]), 1);
            const float v1 = simd_shuffle_down(static_cast<float>(result[1]), 1);
            const float v2 = simd_shuffle_down(static_cast<float>(result[2]), 1);
            const float v3 = simd_shuffle_down(static_cast<float>(result[3]), 1);
            if ((lane & 1u) == 0u) {
              s0 = (((s0 + v0) + v1) + v2) + v3;
              y_sums[(norm_s * HV + hv) * (D / 8) + (lane >> 1u)] = s0;
            }
          }
        }
        """
}
