// Copyright © 2026 Eigen Labs.
//
// Enables the 2-launch `Qwen4ExpHCFold` + `upmix` (`Qwen4ExpHCFused`) path on
// `useCombine == false` final Hyper-Connection mixers (`target.model.hyperConnectionMixer`
// and `mtp.hyperConnectionMixer`), which run 4 times per MTP decode round.
//
// `useCombine == false` mixers omit `blockInjectWeight` because their dummy
// `ones` injection output is discarded by `mix(_:)`. Storing a cached 4-row
// zero `QuantizedLinear` outside the `Module` hierarchy (keyed on
// `ObjectIdentifier(mixer)` + `down.weight.ctx.ctx`, so `Module` reflection and
// `update(verify: [.all])` never visit it) lets `Qwen4ExpHCFused` run the
// entire final mixer in 2 launches instead of `compiledDecodeForward`'s 5-6
// launches.
//
// Checked bit-for-bit against `projectCanonical` at load time (`T = 1...4`,
// 3 magnitudes); any mismatch keeps `compiledDecodeForward`.
// Kill switch: `DARKBLOOM_QWEN4_FINAL_HC_FUSED=0`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum Qwen4ExpFinalHCFused {
    static let envFlag = "DARKBLOOM_QWEN4_FINAL_HC_FUSED"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[envFlag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    static let reuseNextStateEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_MTP_NEXT_STATE_REUSE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    private struct Entry {
        let downPtr: UnsafeMutableRawPointer?
        let upPtr: UnsafeMutableRawPointer?
        let zeroInject: QuantizedLinear
    }

    private struct CachedMixed {
        weak var hyper: MLXArray?
        let hyperCtx: UnsafeMutableRawPointer?
        let mixed: MLXArray
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified: [ObjectIdentifier: Entry] = [:]
    nonisolated(unsafe) private static var mixedCacheMixers: Set<ObjectIdentifier> = []
    nonisolated(unsafe) private static var recentMixed: [ObjectIdentifier: [CachedMixed]] = [:]
    /// Wide verify widths whose single wide launch set matched the chunked mix bit for bit.
    nonisolated(unsafe) private static var wideWidths: [ObjectIdentifier: Set<Int>] = [:]

    /// `DARKBLOOM_QWEN4_FINAL_HC_WIDE=0` keeps W=32/64/96 final mixes on 4-row chunks.
    static let wideEnabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_FINAL_HC_WIDE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
    }()

    /// The zero bank for `Qwen4ExpHCFused.applyWide` on a W=32/64/96 final mix,
    /// where `prepareWide` matched it to the 4-row chunks; nil otherwise.
    static func wideInject(for mixer: Qwen4ExpGatedResidual, width: Int) -> QuantizedLinear? {
        guard wideEnabledByEnvironment,
            lock.withLock({ wideWidths[ObjectIdentifier(mixer)]?.contains(width) == true })
        else { return nil }
        return verifiedInject(for: mixer)
    }

    /// Final mix of a wide verify window (`mix` under the window's scopes) through
    /// the decoder mixers' wide launch set instead of W/4 four-row `apply` calls:
    /// each width is checked bit for bit against the chunked mix it replaces.
    static func prepareWide(_ mixer: Qwen4ExpGatedResidual, hc4: Qwen4ExpHCWindow.Window?) {
        let id = ObjectIdentifier(mixer)
        lock.withLock { wideWidths[id] = nil }
        guard wideEnabledByEnvironment, Qwen4ExpWideWindow.hcChunks, hc4 != nil,
            let zero = verifiedInject(for: mixer)
        else { return }
        let hidden = mixer.hcCount * mixer.hiddenSize
        var report: [String] = []
        for w in CBv2CopiedWide.widths.sorted() where Qwen4ExpWideWindows.isWideWidth(w) {
            func scoped<R>(_ body: () -> R) -> R {
                Qwen4ExpWideWindow.$hc4.withValue(hc4) { Qwen4ExpWideWindow.$rows.withValue(w) { body() } }
            }
            let xs = [Float(0.7), 2.5, 0.02, 1.1].enumerated().map { i, scale in
                (MLXRandom.normal([1, w, hidden], key: MLXRandom.key(UInt64(0x4648_5700 + w * 8 + i))) * scale)
                    .asType(.bfloat16)
            }
            eval(xs)
            guard scoped({ Qwen4ExpHCFused.applyWide(mixer, hyper: xs[0], pending: nil, injection: zero) }) != nil else {
                report.append("W=\(w) unavailable")
                continue
            }
            let refs = xs.map { x in scoped { mixer.mix(x) } }
            eval(refs)
            lock.withLock { _ = wideWidths[id, default: []].insert(w) }
            var ok = true
            for (x, ref) in zip(xs, refs) where ok {
                let got = scoped { mixer.mix(x) }
                ok = got.shape == ref.shape
                    && arrayEqual(got.view(dtype: .uint16), ref.view(dtype: .uint16)).item(Bool.self)
            }
            if !ok { lock.withLock { _ = wideWidths[id]?.remove(w) } }
            report.append("W=\(w) " + (ok ? "\(xs.count) exact" : "mismatch (off)"))
        }
        FileHandle.standardError.write(
            Data("[qwen4-final-hc-wide] \(report.joined(separator: ", "))\n".utf8))
    }

    static func enableMixedCache(for mixer: Qwen4ExpGatedResidual) {
        guard reuseNextStateEnabled, !mixer.useCombine else { return }
        let id = ObjectIdentifier(mixer)
        lock.withLock { _ = mixedCacheMixers.insert(id) }
    }

    static func cachedMixed(for mixer: Qwen4ExpGatedResidual, hyper: MLXArray) -> MLXArray? {
        guard reuseNextStateEnabled, !mixer.useCombine else { return nil }
        let id = ObjectIdentifier(mixer)
        let ctx = hyper.ctx.ctx
        return lock.withLock {
            guard var entries = recentMixed[id], !entries.isEmpty else { return nil }
            entries.removeAll { $0.hyper == nil }
            var hit: MLXArray? = nil
            if let idx = entries.lastIndex(where: { $0.hyper === hyper && $0.hyperCtx == ctx }) {
                hit = entries.remove(at: idx).mixed
            }
            recentMixed[id] = entries.isEmpty ? nil : entries
            return hit
        }
    }

    static func discardCachedMixed(for mixer: Qwen4ExpGatedResidual, hyper: MLXArray) {
        let id = ObjectIdentifier(mixer)
        let ctx = hyper.ctx.ctx
        lock.withLock {
            guard var entries = recentMixed[id], !entries.isEmpty else { return }
            entries.removeAll { $0.hyper == nil || ($0.hyper === hyper && $0.hyperCtx == ctx) }
            recentMixed[id] = entries.isEmpty ? nil : entries
        }
    }

    static func verifiedInject(for mixer: Qwen4ExpGatedResidual) -> QuantizedLinear? {
        guard enabledByEnvironment, !mixer.useCombine, mixer.blockInjectWeight == nil,
            let down = mixer.inputMixWeightDown as? QuantizedLinear,
            let up = mixer.inputMixWeightUp as? QuantizedLinear
        else { return nil }
        let id = ObjectIdentifier(mixer)
        let dPtr = down.weight.ctx.ctx
        let uPtr = up.weight.ctx.ctx
        return lock.withLock {
            guard let entry = verified[id], entry.downPtr == dPtr, entry.upPtr == uPtr else {
                return nil
            }
            return entry.zeroInject
        }
    }

    static func apply(_ mixer: Qwen4ExpGatedResidual, _ hyperInput: MLXArray) -> MLXArray? {
        guard let zeroInject = verifiedInject(for: mixer),
            let plan = Qwen4ExpHCFused.plan(
                hyper: hyperInput, norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                injection: zeroInject, up: mixer.inputMixWeightUp, hcCount: mixer.hcCount,
                hiddenSize: mixer.hiddenSize, foldedRows: false, wideSplit: mixer.wideSplit,
                actOnce: mixer.hcActOnce, fold: mixer.hcFold, foldRPT8: mixer.hcFoldRPT8),
            let out = Qwen4ExpHCFused.apply(
                plan, hyper: hyperInput, pending: nil, norm: mixer.hcNorm,
                down: mixer.inputMixWeightDown, injection: zeroInject)
        else { return nil }
        if reuseNextStateEnabled {
            let id = ObjectIdentifier(mixer)
            let ctx = hyperInput.ctx.ctx
            lock.withLock {
                guard mixedCacheMixers.contains(id) else { return }
                var entries = recentMixed[id] ?? []
                entries.removeAll { $0.hyper == nil || $0.hyperCtx == ctx }
                entries.append(CachedMixed(hyper: hyperInput, hyperCtx: ctx, mixed: out.1))
                if entries.count > 2 { entries.removeFirst(entries.count - 2) }
                recentMixed[id] = entries
            }
        }
        return out.1
    }

    @discardableResult
    static func preCheck(_ mixer: Qwen4ExpGatedResidual) -> Bool {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            !mixer.useCombine, mixer.blockInjectWeight == nil,
            let down = mixer.inputMixWeightDown as? QuantizedLinear,
            let up = mixer.inputMixWeightUp as? QuantizedLinear,
            ObjectIdentifier(type(of: down)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: up)) == ObjectIdentifier(QuantizedLinear.self),
            down.mode == .affine, down.bias == nil,
            down.bits == 8 || (down.bits == 6 && Qwen4ExpHCFold.sixBitDown), down.groupSize == 64,
            down.scales.dtype == .bfloat16
        else { return false }
        let width = mixer.hcCount * mixer.hiddenSize
        guard down.weight.ndim == 2, down.weight.dim(1) * 32 == width * down.bits else {
            return false
        }
        let id = ObjectIdentifier(mixer)
        let dPtr = down.weight.ctx.ctx
        let uPtr = up.weight.ctx.ctx
        if lock.withLock({
            if let hit = verified[id], hit.downPtr == dPtr, hit.upPtr == uPtr { return true }
            return false
        }) {
            return true
        }

        let zeroW = MLXArray.zeros([mixer.hcCount, width / 4], dtype: .uint32)
        let zeroS = MLXArray.zeros([mixer.hcCount, width / down.groupSize], dtype: .bfloat16)
        let zeroB = MLXArray.zeros([mixer.hcCount, width / down.groupSize], dtype: .bfloat16)
        eval(zeroW, zeroS, zeroB)
        let zeroInject = QuantizedLinear(
            weight: zeroW, bias: nil, scales: zeroS, biases: zeroB,
            groupSize: down.groupSize, bits: 8, mode: .affine)

        if mixer.hcActOnce {
            _ = Qwen4ExpHCFused.preCheckActOnce(
                plans: { tokens, folded in
                    Qwen4ExpHCFused.plan(
                        hyper: MLXArray.zeros([1, tokens, width], dtype: .bfloat16),
                        norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                        injection: zeroInject, up: mixer.inputMixWeightUp,
                        hcCount: mixer.hcCount, hiddenSize: mixer.hiddenSize,
                        foldedRows: folded, wideSplit: mixer.wideSplit,
                        actOnce: mixer.hcActOnce, fold: mixer.hcFold,
                        foldRPT8: mixer.hcFoldRPT8)
                }, norm: mixer.hcNorm, down: mixer.inputMixWeightDown, injection: zeroInject)
        }

        var ok = true
        for (probe, (tokens, scale)) in [
            (1, Float(0.7)), (2, Float(2.5)), (3, Float(0.02)), (4, Float(1.1)),
        ].enumerated() where ok {
            let x = (MLXRandom.normal(
                [1, tokens, width], key: MLXRandom.key(UInt64(0x4648_4330 + probe))) * scale)
                .asType(.bfloat16)
            guard
                let plan = Qwen4ExpHCFused.plan(
                    hyper: x, norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                    injection: zeroInject, up: mixer.inputMixWeightUp,
                    hcCount: mixer.hcCount, hiddenSize: mixer.hiddenSize,
                    foldedRows: false, wideSplit: mixer.wideSplit,
                    actOnce: mixer.hcActOnce, fold: mixer.hcFold, foldRPT8: mixer.hcFoldRPT8),
                let cand = Qwen4ExpHCFused.apply(
                    plan, hyper: x, pending: nil, norm: mixer.hcNorm,
                    down: mixer.inputMixWeightDown, injection: zeroInject)
            else {
                ok = false
                break
            }
            let ref = mixer.projectCanonical(x).mixed
            eval(ref, cand.1)
            if !all(ref.view(dtype: .uint16) .== cand.1.view(dtype: .uint16)).item(Bool.self) {
                ok = false
            }
        }

        if ok {
            lock.withLock {
                verified[id] = Entry(downPtr: dPtr, upPtr: uPtr, zeroInject: zeroInject)
            }
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-final-hc] load-time self-check: \(ok ? "ok" : "mismatched (off)")\n"
                    .utf8))
        return ok
    }
}
