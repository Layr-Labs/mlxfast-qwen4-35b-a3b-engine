// Qwen4ExpWideWindow.swift
// Wide copied verify windows (W=16, 32): scope, dense chunking, load-time cold race.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpWideWindow {
    @TaskLocal static var rows = 0
    @TaskLocal static var hc4: Qwen4ExpHCWindow.Window?
    @TaskLocal static var tile4: Qwen4ExpVerifyTile8.Window?

    static let hcChunks = flagOn("DARKBLOOM_QWEN4_WIDE_HC_CHUNKS")
    static let layerAsync = flagOn("DARKBLOOM_QWEN4_WIDE_LAYER_ASYNC")
    static let raceCutoff: Double = 0.96
    static let raceMode: String = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_RACE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch raw {
        case "force", "off": return raw!
        default: return "race"
        }
    }()
    static let denseChunkOverride: Int? = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_WIDE_DENSE_CHUNK"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard let raw, let v = Int(raw), [0, 4, 8, 16].contains(v) else { return nil }
        return v
    }()

    private static func flagOn(_ key: String) -> Bool {
        let raw = Qwen4ExpEnvironment.snapshot[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "no", "off"].contains(raw ?? "")
    }

    static func denseChunk(_ linear: Linear, rows: Int, plain: Bool) -> Int? {
        guard rows >= 16 else { return nil }
        guard rows % 4 == 0 else { return rows > 16 ? 16 : nil }
        let wider: Int? = rows > 16 ? 16 : nil
        guard plain, let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.mode == .affine, q.bits == 8, q.bias == nil, q.biases != nil
        else { return wider }
        if let f = denseChunkOverride { return f == 0 ? wider : (f < rows ? f : nil) }
        let k = q.scales.dim(-1) * q.groupSize
        let n = q.shape.0
        let chunk: Int
        switch (k, n) {
        case (2048, 12_352), (4096, 2048): chunk = 8
        case (2048, 8192): chunk = multiTokenChecked(q) ? 8 : 16
        default: chunk = 16
        }
        return chunk < rows ? chunk : nil
    }

    static func multiTokenChecked(_ linear: Linear) -> Bool {
        guard let q = linear as? QuantizedLinear,
            ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
            q.mode == .affine, q.bits == 8, q.groupSize == 64, q.bias == nil,
            q.scales.dtype == .bfloat16
        else { return false }
        return stateLock.withLock { multiTokenShapes.contains([q.scales.dim(-1) * q.groupSize, q.shape.0]) }
    }

    private static let stateLock = NSLock()
    nonisolated(unsafe) private static var multiTokenShapes = Set<[Int]>()
    nonisolated(unsafe) private static var racedOK = Set<Int>()
    static let multiTokenCandidates = [[2048, 8192]]

    static func prepareDense() {
        var checked = Set<[Int]>()
        defer { stateLock.withLock { multiTokenShapes = checked } }
        guard !CBv2CopiedWide.widths.isEmpty, Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpAffineQMV.isEnabled()
        else { return }
        var report = [String]()
        for shape in multiTokenCandidates {
            let (k, n) = (shape[0], shape[1])
            let w = (MLXRandom.normal([n, k], key: MLXRandom.key(UInt64(0x5744_454E + k + n))) * 0.02)
                .asType(.bfloat16)
            let (qw, qs, qb) = MLX.quantized(w, groupSize: 64, bits: 8)
            guard let qb else { continue }
            let linear = QuantizedLinear(
                weight: qw, bias: nil, scales: qs, biases: qb, groupSize: 64, bits: 8)
            var ok = true
            for (probe, scale) in [(1, Float(0.5)), (2, Float(4)), (3, Float(0.01))] where ok {
                let x = (MLXRandom.normal(
                    [1, 16, k], key: MLXRandom.key(UInt64(0x5744_0000 + 16 * probe + k))) * scale)
                    .asType(.bfloat16)
                let want = concatenated(
                    (0 ..< 16).map { Qwen4ExpAffineQMM.apply(linear, x[0..., $0 ..< ($0 + 1), 0...]) },
                    axis: 1)
                let got = chunked(x, rows: 8) { Qwen4ExpAffineQMM.apply(linear, $0, multiToken: true) }
                let differ = (got.view(dtype: .uint16) .!= want.view(dtype: .uint16)).sum()
                CBv2DeferredHostFill.resolveBeforeEvaluation()
                eval(differ)
                ok = got.shape == want.shape && differ.item(Int.self) == 0
            }
            if ok { checked.insert(shape) }
            report.append("\(k)x\(n) \(ok ? "mt" : "16")")
        }
        FileHandle.standardError.write(
            Data("[qwen4-wide-dense] \(report.joined(separator: ", "))\n".utf8))
    }

    static func chunked(_ x: MLXArray, rows chunk: Int, _ body: (MLXArray) -> MLXArray) -> MLXArray {
        let n = x.dim(1)
        let tile = chunk <= 4 ? tile4 : nil
        return concatenated(
            stride(from: 0, to: n, by: chunk).map { start in
                $rows.withValue(0) {
                    Qwen4ExpVerifyTile8.$window.withValue(tile) {
                        body(x[0..., start ..< min(start + chunk, n), 0...])
                    }
                }
            }, axis: 1)
    }

    /// Cold-DRAM per-token race across 12 distinct layers (+ scaled PlaneHead)
    /// comparing W=16/32 vs W=8 so wide copy never slows down P2/P3.
    static func coldRace(
        _ model: Qwen4ExpTextModelInner, planeHead: Qwen4ExpPlaneHead, lmHead: Linear?,
        validLimit: Int, hcWindow: Qwen4ExpHCWindow, verifyTile8: Qwen4ExpVerifyTile8
    ) {
        stateLock.withLock { racedOK.removeAll() }
        guard !CBv2CopiedWide.widths.isEmpty, Device.defaultDevice().deviceType == .gpu,
            raceMode != "off"
        else { return }
        let usePair8Head = planeHead.hasPair8
        let eligible = CBv2CopiedWide.widths.filter {
            Qwen4ExpGDNDeferred.active(positions: $0)
                && Qwen4ExpPairExperts.wideIsServed(windows: $0 / 4)
                && PagedLayerCache.qwen4WideSDPAActive(.bfloat16, width: $0)
                && Qwen4ExpCompiledMoE.isEnabled && Qwen4ExpFusions.isEnabled
                && (!usePair8Head || planeHead.supportsWide(width: $0, limit: validLimit))
        }
        if raceMode == "force" {
            stateLock.withLock { racedOK = Set(eligible) }
            FileHandle.standardError.write(
                Data("[qwen4-wide-race] force enabled: \(eligible.sorted())\n".utf8))
            return
        }
        guard !eligible.isEmpty, model.layers.count >= 12, let lmHead else { return }
        let hc4 = hcWindow.window(rows: 4)
        let t4 = verifyTile8.window(rows: 4)
        let nSample = 12
        let sample = (0 ..< nSample).map { model.layers[$0 * (model.layers.count - 1) / (nSample - 1)] }
        let headScale = Double(nSample) / Double(model.layers.count)
        let maxW = eligible.max() ?? 16
        var inputsX = [MLXArray](), inputsH = [MLXArray](), inputsI = [MLXArray]()
        var inputsO = [MLXArray]()
        var gdnStates = [(conv: MLXArray, ssm: MLXArray)]()
        var toEval = [MLXArray]()
        for i in 0 ..< nSample {
            let hc = sample[i].attnHyperConnection.hcCount
            let x = (MLXRandom.normal([1, maxW, 2048], key: MLXRandom.key(UInt64(0x5752_0000 + i))) * 0.25).asType(.bfloat16)
            let h = (MLXRandom.normal([1, maxW, hc * 2048], key: MLXRandom.key(UInt64(0x5752_8000 + i))) * 0.25).asType(.bfloat16)
            let inj = (MLXRandom.normal([1, maxW, hc], key: MLXRandom.key(UInt64(0x5752_9000 + i))) * 0.25).asType(.bfloat16)
            let o = (MLXRandom.normal([1, maxW, 4096], key: MLXRandom.key(UInt64(0x5752_A000 + i))) * 0.25).asType(.bfloat16)
            inputsX.append(x); inputsH.append(h); inputsI.append(inj); inputsO.append(o)
            toEval += [x, h, inj, o]
            if let gdn = sample[i].linearAttn {
                let conv = (MLXRandom.normal([1, 3, gdn.convDim], key: MLXRandom.key(UInt64(0x5752_5000 + i))) * 0.1).asType(.bfloat16)
                let ssm = (MLXRandom.normal([1, gdn.numVHeads, 128, 128], key: MLXRandom.key(UInt64(0x5752_6000 + i))) * 0.05).asType(.float32)
                gdnStates.append((conv, ssm)); toEval += [conv, ssm]
            } else {
                gdnStates.append((MLXArray(0), MLXArray(0)))
            }
        }
        let headX = (MLXRandom.normal([1, maxW, 2048], key: MLXRandom.key(0x5752_7000)) * 0.25).asType(.bfloat16)
        toEval.append(headX)
        CBv2DeferredHostFill.resolveBeforeEvaluation()
        eval(toEval)

        func runLayer(_ i: Int, width: Int) -> [MLXArray] {
            let layer = sample[i]
            let x = inputsX[i][0..., 0 ..< width, 0...]
            let h = inputsH[i][0..., 0 ..< width, 0...]
            let inj = inputsI[i][0..., 0 ..< width, 0...]
            let o = inputsO[i][0..., 0 ..< width, 0...]
            let ws = (0 ..< width / 4).map { x[0..., (4 * $0) ..< (4 * $0 + 4), 0...] }
            var roots = [MLXArray]()
            $tile4.withValue(t4) {
                $hc4.withValue(hc4) {
                    $rows.withValue(width > 8 ? width : 0) {
                        Qwen4ExpHCWindow.$current.withValue(hc4) {
                            Qwen4ExpVerifyTile8.$window.withValue(t4) {
                                if width > 8 {
                                    let a = layer.attnHyperConnection.injectThenProject(branch: x, hyper: h, injection: inj)
                                    let m = layer.mlpHyperConnection.injectThenProject(branch: x, hyper: h, injection: inj)
                                    roots += [a.1, m.1]
                                    if let gdn = layer.linearAttn {
                                        let s = gdnStates[i]
                                        let p = gdn.projectInputs(x, B: 1, S: width)
                                        roots.append(Qwen4ExpAffineQMM.apply(gdn.outProj, o))
                                        if let w = Qwen4ExpGDNDeferred.wideStep(gdn, qkv: p.qkv, z: p.z, a: p.a, b: p.b, convState: s.conv, ssm: s.ssm) {
                                            roots.append(w.step.normed)
                                        }
                                    } else if let attn = layer.selfAttn {
                                        roots += [Qwen4ExpAffineQMM.apply(attn.qProj, x), Qwen4ExpAffineQMM.apply(attn.oProj, o)]
                                    }
                                    if let out = layer.wideExperts.run(layer.mlp, ws) { roots.append(contentsOf: out) }
                                } else {
                                    let x0 = ws[0], x1 = ws[1]
                                    let h0 = h[0..., 0 ..< 4, 0...], h1 = h[0..., 4 ..< 8, 0...]
                                    let i0 = inj[0..., 0 ..< 4, 0...], i1 = inj[0..., 4 ..< 8, 0...]
                                    let o0 = o[0..., 0 ..< 4, 0...], o1 = o[0..., 4 ..< 8, 0...]
                                    let a = Qwen4ExpHCWindow.pairing(hyper: h0, branch: x0, inject: i0) {
                                        (layer.attnHyperConnection.injectThenProject(branch: x0, hyper: h0, injection: i0),
                                         layer.attnHyperConnection.injectThenProject(branch: x1, hyper: h1, injection: i1))
                                    }
                                    let m = Qwen4ExpHCWindow.pairing(hyper: h0, branch: x0, inject: i0) {
                                        (layer.mlpHyperConnection.injectThenProject(branch: x0, hyper: h0, injection: i0),
                                         layer.mlpHyperConnection.injectThenProject(branch: x1, hyper: h1, injection: i1))
                                    }
                                    roots += [a.0.1, a.1.1, m.0.1, m.1.1]
                                    if let gdn = layer.linearAttn {
                                        let s = gdnStates[i]
                                        if let pi = gdn.pairedInputs(x0, x1) {
                                            if let ps = Qwen4ExpGDNDeferred.pairStep(gdn, qkv: pi.both.qkv, z: pi.both.z, a: pi.both.a, b: pi.both.b, convState: s.conv, ssm: s.ssm) {
                                                roots.append(ps.normed)
                                            }
                                            roots.append(contentsOf: [pi.both.qkv])
                                        } else {
                                            let p = gdn.projectInputs(x, B: 1, S: 8)
                                            roots.append(p.qkv)
                                        }
                                        if let po = Qwen4ExpVerifyTile8.pairOutput(gdn.outProj, o0, o1) {
                                            roots += [po.0, po.1]
                                        } else {
                                            roots.append(Qwen4ExpAffineQMM.apply(gdn.outProj, o))
                                        }
                                    } else if let attn = layer.selfAttn {
                                        if let pp = attn.pairedProjections(x0, x1) {
                                            roots.append(contentsOf: pp.joined)
                                        } else {
                                            roots.append(Qwen4ExpAffineQMM.apply(attn.qProj, x))
                                        }
                                        let po = attn.pairedOutput(o0, o1)
                                        roots += [po.0, po.1]
                                    }
                                    if let out = layer.pairedExperts.run(layer.mlp, x0, x1) { roots += [out.0, out.1] }
                                }
                            }
                        }
                    }
                }
            }
            return roots
        }

        func timeWidth(_ width: Int) -> Double {
            var layerNs: UInt64 = 0
            for i in 0 ..< nSample {
                let r = runLayer(i, width: width)
                let t0 = DispatchTime.now().uptimeNanoseconds
                if !r.isEmpty { eval(r) }
                layerNs += DispatchTime.now().uptimeNanoseconds - t0
            }
            let hx = headX[0..., 0 ..< width, 0...]
            let t0 = DispatchTime.now().uptimeNanoseconds
            if usePair8Head {
                if width > 8, let p = planeHead.pickWide(lmHead, mixed: hx, limit: validLimit) {
                    eval(p.tokens, p.nonFinite)
                } else if let p = planeHead.pickPair8(lmHead, a: hx[0..., 0 ..< 4, 0...], b: hx[0..., 4 ..< 8, 0...], limit: validLimit) {
                    eval(p.a.tokens, p.b.tokens)
                }
            } else {
                var headRoots = [MLXArray]()
                for c in stride(from: 0, to: width, by: 4) {
                    if let p = planeHead.pick(lmHead, x: hx[0..., c ..< (c + 4), 0...], limit: validLimit) {
                        headRoots += [p.tokens, p.nonFinite]
                    }
                }
                if !headRoots.isEmpty { eval(headRoots) }
            }
            let headNs = DispatchTime.now().uptimeNanoseconds - t0
            return (Double(layerNs) + Double(headNs) * headScale) / 1e6
        }

        // One cold warmup per width to rule out first-dispatch overhead.
        for w in [8] + eligible.sorted() { _ = timeWidth(w) }
        var tot = [Int: Double]()
        for iter in 0 ..< 2 {
            let order = iter % 2 == 0 ? ([8] + eligible.sorted()) : (eligible.sorted().reversed() + [8])
            for w in order {
                tot[w, default: 0] += timeWidth(w)
            }
        }
        let w8PerTok = (tot[8] ?? 0) / 16.0
        var passed = Set<Int>()
        for w in eligible.sorted() {
            let wPerTok = (tot[w] ?? 0) / (2.0 * Double(w))
            let ratio = w8PerTok > 0 ? wPerTok / w8PerTok : 9.9
            let ok = ratio < raceCutoff
            if ok { passed.insert(w) }
            FileHandle.standardError.write(Data(String(
                format: "[qwen4-wide-race] W=%d: %.3f vs w8 %.3f ms/tok (ratio=%.3f, cut=%.2f) -> %@\n",
                w, wPerTok, w8PerTok, ratio, raceCutoff, ok ? "ENABLED" : "REJECTED").utf8))
        }
        stateLock.withLock { racedOK = passed }
        planeHead.resetPair8State()
    }

    static func serves(width: Int, position: Int, tokenBudget: Int) -> Bool {
        guard CBv2CopiedWide.widths.contains(width), [16, 32].contains(width), position >= 0,
            stateLock.withLock({ racedOK.contains(width) }),
            Qwen4ExpGDNDeferred.active(positions: width),
            Qwen4ExpPairExperts.wideIsServed(windows: width / 4),
            PagedLayerCache.qwen4WideSDPAActive(.bfloat16, width: width),
            Qwen4ExpCompiledMoE.isEnabled, Qwen4ExpFusions.isEnabled
        else { return false }
        return position + width <= tokenBudget
    }

    static let logServed = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_COPY_PREFIX_LOG"] == "1"
    nonisolated(unsafe) private static var loggedWidths = Set<Int>()

    static func width(of tokens: MLXArray) -> Int {
        guard tokens.ndim == 2, tokens.dim(0) == 1, tokens.dim(1) > 8,
            CBv2CopiedWide.widths.contains(tokens.dim(1))
        else { return 0 }
        let w = tokens.dim(1)
        if logServed && stateLock.withLock({ loggedWidths.insert(w).inserted }) {
            FileHandle.standardError.write(Data("[qwen4-wide] served W=\(w)\n".utf8))
        }
        return w
    }

    static func experts(_ layer: Qwen4ExpDecoderLayer, _ x: MLXArray) -> MLXArray? {
        let r = x.ndim == 3 ? x.dim(1) : 0
        guard rows > 8, r == rows, x.dim(0) == 1, r % 4 == 0 else { return nil }
        let windows = (0 ..< r / 4).map { x[0..., (4 * $0) ..< (4 * $0 + 4), 0...] }
        guard let out = layer.wideExperts.run(layer.mlp, windows) else { return nil }
        return concatenated(out, axis: 1)
    }
}

extension Qwen4ExpTextModel: CBv2MTPWideVerifyServing {
    package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
        Qwen4ExpWideWindow.serves(
            width: width, position: position, tokenBudget: configuration.indexerBudget)
    }
}

extension Qwen4ExpModel: CBv2MTPWideVerifyServing {
    package func cbv2ServesWideVerify(width: Int, position: Int) -> Bool {
        languageModel.cbv2ServesWideVerify(width: width, position: position)
    }
}
