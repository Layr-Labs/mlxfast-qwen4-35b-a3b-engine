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

    private struct Entry {
        let downPtr: UnsafeMutableRawPointer?
        let upPtr: UnsafeMutableRawPointer?
        let pendingWidths: Set<Int>
        let zeroInject: QuantizedLinear
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verified: [ObjectIdentifier: Entry] = [:]

    static func verifiedInject(
        for mixer: Qwen4ExpGatedResidual, pendingWidth: Int? = nil
    ) -> QuantizedLinear? {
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
            if let pendingWidth, !entry.pendingWidths.contains(pendingWidth) {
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
        return out.1
    }

    static let injectEnabled: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_FINAL_HC_INJECT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return !["0", "false", "off", "no"].contains(raw ?? "")
            && Qwen4ExpHyperConnectionCompile.residualFusionEnabled()
            && Qwen4ExpDecodeProfile.dumpDirectory == nil
            && Qwen4ExpDecodeProfile.dumpStagesPosition == nil
            && !Qwen4ExpDecodeProfile.evaluatingHooksArmed
            && Qwen4ExpStageRepeat.spec == nil
            && Qwen4ExpEnvironment.snapshot["DARKBLOOM_QWEN4_STAGE_REPEAT"] == nil
    }()

    static func applyPending(
        _ mixer: Qwen4ExpGatedResidual, branch: MLXArray, hyper: MLXArray, injection: MLXArray
    ) -> (hidden: MLXArray, mixed: MLXArray)? {
        guard injectEnabled, hyper.ndim == 3,
            let zero = verifiedInject(for: mixer, pendingWidth: hyper.dim(1))
        else { return nil }
        return runPending(mixer, zero, branch, hyper, injection)
    }

    private static func runPending(
        _ mixer: Qwen4ExpGatedResidual, _ zero: QuantizedLinear,
        _ branch: MLXArray, _ hyper: MLXArray, _ injection: MLXArray
    ) -> (MLXArray, MLXArray)? {
        guard Device.defaultDevice().deviceType == .gpu,
            Qwen4ExpHyperConnectionCompile.eligible(hyper), hyper.dim(1) <= 4,
            branch.shape == [1, hyper.dim(1), mixer.hiddenSize],
            injection.shape == [1, hyper.dim(1), mixer.hcCount],
            branch.dtype == .bfloat16, injection.dtype == .bfloat16,
            let plan = Qwen4ExpHCFused.plan(
                hyper: hyper, norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                injection: zero, up: mixer.inputMixWeightUp, hcCount: mixer.hcCount,
                hiddenSize: mixer.hiddenSize, foldedRows: false, wideSplit: mixer.wideSplit,
                actOnce: mixer.hcActOnce, fold: mixer.hcFold, foldRPT8: mixer.hcFoldRPT8)
        else { return nil }
        // A residual-only task-local projection can differ from the load-time path.
        return Qwen4ExpHCWindow.$current.withValue(nil) {
            guard let out = Qwen4ExpHCFused.apply(
                plan, hyper: hyper, pending: (branch, injection), norm: mixer.hcNorm,
                down: mixer.inputMixWeightDown, injection: zero)
            else { return nil }
            return (out.0, out.1)
        }
    }

    private static func checkPending(_ mixer: Qwen4ExpGatedResidual, _ zero: QuantizedLinear)
        throws -> Set<Int>
    {
        var widths = Set<Int>()
        for t in 1 ... 4 {
            func sample(_ n: Int, _ seed: Int, _ poison: Bool) -> MLXArray {
                let shape = [1, t, n]
                let x = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(0x1800 + t * 8 + seed)))
                    .asType(.bfloat16)
                guard poison else { return x }
                var bits = [UInt16](repeating: 0x3f80, count: n * t)
                bits[0] = 0x7fc1
                bits[bits.count - 1] = 0xffe5
                bits[n / 2] = 0x7f91
                return MLXArray(bits).reshaped(shape).view(dtype: .bfloat16)
            }
            var bitExact = true
            for bad in 0 ... 4 {
                let b = sample(mixer.hiddenSize, 1, bad == 1 || bad == 4)
                let h = sample(mixer.hiddenSize * mixer.hcCount, 2, bad == 2 || bad == 4)
                let g = sample(mixer.hcCount, 3, bad == 3 || bad == 4)
                let ref = Qwen4ExpDecoderLayer.applyHyperInjection(
                    branch: b, hyper: h, injection: g)
                guard let plan = Qwen4ExpHCFused.plan(
                    hyper: ref, norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                    injection: zero, up: mixer.inputMixWeightUp, hcCount: mixer.hcCount,
                    hiddenSize: mixer.hiddenSize, foldedRows: false, wideSplit: mixer.wideSplit,
                    actOnce: mixer.hcActOnce, fold: mixer.hcFold, foldRPT8: mixer.hcFoldRPT8),
                    let old = Qwen4ExpHCFused.apply(
                        plan, hyper: ref, pending: nil, norm: mixer.hcNorm,
                        down: mixer.inputMixWeightDown, injection: zero),
                    let (hidden, mixed) = runPending(mixer, zero, b, h, g),
                    ref.shape == hidden.shape, old.1.shape == mixed.shape,
                    [ref, hidden, old.1, mixed].allSatisfy({ $0.dtype == .bfloat16 })
                else {
                    bitExact = false
                    break
                }
                let hOK = all(ref.view(dtype: .uint16) .== hidden.view(dtype: .uint16))
                let mOK = all(old.1.view(dtype: .uint16) .== mixed.view(dtype: .uint16))
                try checkedEval(hOK, mOK)
                guard hOK.item(Bool.self), mOK.item(Bool.self) else {
                    bitExact = false
                    break
                }
            }
            guard bitExact else { continue }
            var cases: [(MLXArray, MLXArray, MLXArray)] = []
            for idx in 0 ..< 3 {
                let b = MLXRandom.normal(
                    [1, t, mixer.hiddenSize], key: MLXRandom.key(UInt64(0x1880 + t * 8 + idx)))
                    .asType(.bfloat16)
                let h = MLXRandom.normal(
                    [1, t, mixer.hiddenSize * mixer.hcCount],
                    key: MLXRandom.key(UInt64(0x18A0 + t * 8 + idx))
                ).asType(.bfloat16)
                let g = MLXRandom.normal(
                    [1, t, mixer.hcCount], key: MLXRandom.key(UInt64(0x18C0 + t * 8 + idx)))
                    .asType(.bfloat16)
                try checkedEval(b, h, g)
                cases.append((b, h, g))
            }
            let faster = try Qwen4ExpKernelChoice.preferAlternative(
                "final HC inject rows=\(t)", outputs: 2
            ) { useCandidate, idx in
                let (b, h, g) = cases[idx]
                if useCandidate {
                    guard let out = runPending(mixer, zero, b, h, g) else { return [] }
                    return [out.0, out.1]
                }
                let ref = Qwen4ExpDecoderLayer.applyHyperInjection(
                    branch: b, hyper: h, injection: g)
                let mixed: MLXArray
                if let plan = Qwen4ExpHCFused.plan(
                    hyper: ref, norm: mixer.hcNorm, down: mixer.inputMixWeightDown,
                    injection: zero, up: mixer.inputMixWeightUp, hcCount: mixer.hcCount,
                    hiddenSize: mixer.hiddenSize, foldedRows: false, wideSplit: mixer.wideSplit,
                    actOnce: mixer.hcActOnce, fold: mixer.hcFold, foldRPT8: mixer.hcFoldRPT8),
                    let fast = Qwen4ExpHCFused.apply(
                        plan, hyper: ref, pending: nil, norm: mixer.hcNorm,
                        down: mixer.inputMixWeightDown, injection: zero)
                {
                    mixed = fast.1
                } else {
                    mixed = mixer.mix(ref)
                }
                return [ref, mixed]
            }
            if faster { widths.insert(t) }
        }
        return widths
    }

    @discardableResult
    static func preCheck(_ mixer: Qwen4ExpGatedResidual, assistant: Bool = false) -> Bool {
        guard enabledByEnvironment, Device.defaultDevice().deviceType == .gpu,
            !mixer.useCombine, mixer.blockInjectWeight == nil,
            let down = mixer.inputMixWeightDown as? QuantizedLinear,
            let up = mixer.inputMixWeightUp as? QuantizedLinear,
            ObjectIdentifier(type(of: down)) == ObjectIdentifier(QuantizedLinear.self),
            ObjectIdentifier(type(of: up)) == ObjectIdentifier(QuantizedLinear.self),
            down.mode == .affine, down.bias == nil, down.bits == 8, down.groupSize == 64,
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

        let zeroW = MLXArray.zeros([mixer.hcCount, down.weight.dim(1)], dtype: .uint32)
        let zeroS = MLXArray.zeros([mixer.hcCount, width / down.groupSize], dtype: .bfloat16)
        let zeroB = MLXArray.zeros([mixer.hcCount, width / down.groupSize], dtype: .bfloat16)
        eval(zeroW, zeroS, zeroB)
        let zeroInject = QuantizedLinear(
            weight: zeroW, bias: nil, scales: zeroS, biases: zeroB,
            groupSize: down.groupSize, bits: down.bits, mode: .affine)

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
            let pendingWidths: Set<Int> = (assistant && injectEnabled ? ((try? withError { error -> Set<Int> in
                let passed = try checkPending(mixer, zeroInject)
                try error.check()
                return passed
            }) ?? []) : [])
            FileHandle.standardError.write(
                Data("[qwen4-final-hc] pending_widths=\(pendingWidths.sorted())\n".utf8))
            lock.withLock {
                verified[id] = Entry(
                    downPtr: dPtr, upPtr: uPtr, pendingWidths: pendingWidths,
                    zeroInject: zeroInject)
            }
        }
        FileHandle.standardError.write(
            Data(
                "[qwen4-final-hc] load-time self-check: \(ok ? "ok" : "mismatched (off)")\n"
                    .utf8))
        return ok
    }
}
