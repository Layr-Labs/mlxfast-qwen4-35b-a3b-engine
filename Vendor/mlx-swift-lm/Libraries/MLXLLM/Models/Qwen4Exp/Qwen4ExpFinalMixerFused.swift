// Copyright © 2026 Eigen Labs.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// The final hyper-connection mixer (`useCombine == false`: the target's and
/// the MTP head's `hyper_connection_mixer`) on `Qwen4ExpHCFused`'s two
/// launches, with the last layer's pending injection folded in.
///
/// That mixer has no `block_inject_weight`, so `Qwen4ExpHCFused.plan` declines
/// it and it runs the compiled canonical trace (norm, down, silu, up, sigmoid,
/// product, stream sum, mean scale) after a separate injection launch: about
/// nine launches where the decoder mixers take two.
///
/// A zero inject bank of the decoder mixers' geometry (`[hc, K]`, 8-bit,
/// group 64) makes the fused plan apply. The launch's `hidden` and `mixed` do
/// not read the inject rows' products: `hidden` is the injection, and `mixed`
/// comes from the norm, the down rows and the up-mix. Only the discarded
/// `injection` output reads the zero bank.
///
/// Used only after `preCheckFinalFused` matched today's path bit for bit at
/// every width it serves.
enum Qwen4ExpFinalMixerFused {
    static let flag = "DARKBLOOM_QWEN4_FINAL_HC_FUSED"

    static let enabledByEnvironment: Bool = {
        let raw = Qwen4ExpEnvironment.snapshot[flag]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        // OFF by default: 547322bc, which carries it, measured slower than b0628428 on the judge.
        return !["0", "false", "off", "no"].contains(raw ?? "0")
    }()
    /// Tests only (nil: the environment's choice).
    @TaskLocal static var enabledOverride: Bool?
    static var isEnabled: Bool { enabledOverride ?? enabledByEnvironment }

    /// One mixer's zero bank and self-check verdict.
    final class State: @unchecked Sendable {
        let lock = NSLock()
        var bank: QuantizedLinear?
        var bankRefused = false
        var verdict: Bool?
    }

    private final class Entry {
        weak var owner: Qwen4ExpGatedResidual?
        let state = State()
        init(_ owner: Qwen4ExpGatedResidual) { self.owner = owner }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [ObjectIdentifier: Entry] = [:]
    nonisolated(unsafe) private static var calls = 0

    /// The mixer's state. An address reused by another mixer gets a new one.
    static func state(for mixer: Qwen4ExpGatedResidual) -> State {
        lock.withLock {
            let id = ObjectIdentifier(mixer)
            if let entry = entries[id], entry.owner === mixer { return entry.state }
            let entry = Entry(mixer)
            entries[id] = entry
            return entry.state
        }
    }

    static func record() { lock.withLock { calls += 1 } }
    /// Final mixers served by the fused launches (tests).
    static func snapshot() -> Int { lock.withLock { calls } }

    static func log(_ message: String) {
        FileHandle.standardError.write(Data(("[qwen4-final-hc] " + message + "\n").utf8))
    }
}

extension Qwen4ExpGatedResidual {
    /// The zero inject bank, made once; nil for decoder mixers and banks the
    /// fused mixer does not cover.
    private func finalInjectBank() -> QuantizedLinear? {
        let state = Qwen4ExpFinalMixerFused.state(for: self)
        return state.lock.withLock { () -> QuantizedLinear? in
            if let bank = state.bank { return bank }
            if state.bankRefused { return nil }
            guard !useCombine, blockInjectWeight == nil,
                let down = inputMixWeightDown as? QuantizedLinear,
                down.mode == .affine, down.bias == nil, down.groupSize == 64, down.bits == 8,
                down.scales.dtype == .bfloat16
            else {
                state.bankRefused = true
                return nil
            }
            let width = hcCount * hiddenSize
            let weight = MLXArray.zeros([hcCount, width * 8 / 32], dtype: .uint32)
            let scales = MLXArray.zeros([hcCount, width / 64], dtype: .bfloat16)
            let biases = MLXArray.zeros([hcCount, width / 64], dtype: .bfloat16)
            eval(weight, scales, biases)
            let bank = QuantizedLinear(
                weight: weight, bias: nil, scales: scales, biases: biases, groupSize: 64,
                bits: 8, mode: .affine)
            state.bank = bank
            return bank
        }
    }

    private func finalFusedShapes(branch: MLXArray, hyper: MLXArray, injection: MLXArray) -> Bool {
        guard hyper.ndim == 3, hyper.dim(0) == 1,
            (1 ... Qwen4ExpHCFused.maxTokens).contains(hyper.dim(1)),
            hyper.dim(2) == hcCount * hiddenSize,
            hyper.dtype == .bfloat16, branch.dtype == .bfloat16, injection.dtype == .bfloat16
        else { return false }
        let tokens = hyper.dim(1)
        return branch.shape == [1, tokens, hiddenSize] && injection.shape == [1, tokens, hcCount]
    }

    /// The two launches; nil where the fused plan declines.
    private func finalFusedLaunch(
        branch: MLXArray, hyper: MLXArray, injection: MLXArray, bank: QuantizedLinear
    ) -> (residual: MLXArray, mixed: MLXArray)? {
        guard
            let plan = Qwen4ExpHCFused.plan(
                hyper: hyper, norm: hcNorm, down: inputMixWeightDown, injection: bank,
                up: inputMixWeightUp, hcCount: hcCount, hiddenSize: hiddenSize,
                foldedRows: false, wideSplit: wideSplit, actOnce: hcActOnce, fold: hcFold,
                foldRPT8: hcFoldRPT8),
            let out = Qwen4ExpHCFused.apply(
                plan, hyper: hyper, pending: (branch, injection), norm: hcNorm,
                down: inputMixWeightDown, injection: bank)
        else { return nil }
        return (out.0, out.1)
    }

    /// `(keep(hyper + branch ⊗ injection), mix(that))` in two launches, or nil
    /// (the caller then materializes and calls `mix`, as today).
    func mixFinal(branch: MLXArray, hyper: MLXArray, injection: MLXArray)
        -> (residual: MLXArray, mixed: MLXArray)?
    {
        guard Qwen4ExpFinalMixerFused.isEnabled, !useCombine,
            Qwen4ExpDecodeProfile.dumpDirectory == nil,
            finalFusedShapes(branch: branch, hyper: hyper, injection: injection)
        else { return nil }
        let state = Qwen4ExpFinalMixerFused.state(for: self)
        guard state.lock.withLock({ state.verdict }) == true, let bank = finalInjectBank(),
            let out = finalFusedLaunch(
                branch: branch, hyper: hyper, injection: injection, bank: bank)
        else { return nil }
        Qwen4ExpFinalMixerFused.record()
        return out
    }

    /// Load-time self-check at every width the fused mixer serves: `hidden`
    /// and `mixed` against today's injection and `mix`, bit for bit. One
    /// mismatch keeps today's path at every width. Call it after the other HC
    /// self-checks, so the probes run on the launches serving takes.
    @discardableResult
    func preCheckFinalFused() -> (checked: Int, failed: Int) {
        let state = Qwen4ExpFinalMixerFused.state(for: self)
        guard Qwen4ExpFinalMixerFused.isEnabled, !useCombine, let bank = finalInjectBank() else {
            return (0, 0)
        }
        let width = hcCount * hiddenSize
        var checked = 0
        var failed = 0
        for tokens in 1 ... Qwen4ExpHCFused.maxTokens {
            let seed = UInt64(8_800 + tokens * 3)
            let hyper = (MLXRandom.normal([1, tokens, width], key: MLXRandom.key(seed)) * 3)
                .asType(.bfloat16)
            let branch = (MLXRandom.normal([1, tokens, hiddenSize], key: MLXRandom.key(seed + 1))
                * 2).asType(.bfloat16)
            let gate = MLXRandom.normal([1, tokens, hcCount], key: MLXRandom.key(seed + 2))
            let injection = (sigmoid(gate) * 2).asType(.bfloat16)
            let referenceHidden =
                Qwen4ExpFusions.isEnabled
                ? Qwen4ExpFusions.hyperInjection(
                    branch: branch, hyper: hyper, injection: injection)
                : Self.hyperInjectionGraph(branch: branch, hyper: hyper, injection: injection)
            let referenceMixed = mix(referenceHidden)
            checked += 1
            guard
                let out = finalFusedLaunch(
                    branch: branch, hyper: hyper, injection: injection, bank: bank)
            else {
                failed += 1
                continue
            }
            CBv2DeferredHostFill.resolveBeforeEvaluation()
            eval(referenceHidden, referenceMixed, out.residual, out.mixed)
            var matched = true
            for (a, b) in [(referenceHidden, out.residual), (referenceMixed, out.mixed)] {
                guard a.shape == b.shape, a.dtype == b.dtype, a.dtype.size == 2 else {
                    matched = false
                    break
                }
                let differing = notEqual(a.view(dtype: .uint16), b.view(dtype: .uint16))
                    .asType(.int32).sum().item(Int.self)
                if differing != 0 {
                    matched = false
                    break
                }
            }
            if !matched { failed += 1 }
        }
        let ok = checked > 0 && failed == 0
        state.lock.withLock { state.verdict = ok }
        Qwen4ExpFinalMixerFused.log(
            "load-time self-check: \(checked) widths, \(failed) mismatched"
                + (ok ? "" : " (keeps the compiled trace)"))
        return (checked, failed)
    }
}
