// Copyright © 2026 Eigen Labs / Darkbloom Assignment 1.
//
// Draft-only re-quantization of the Lightning MTP layer's own projections.

import Foundation
import MLX
import MLXNN

/// The embedded 1-layer Lightning MTP module ships its own projections at
/// 8 bits (fc_embedding, fc_hidden, q/k/v/o, the indexer's qk projection and
/// the shared expert; the routed experts are already 4-bit). They are read on
/// every draft step and every committed-history step, about 41 MB a step.
/// At load this re-quantizes them in memory to `bits` (affine, group 64):
/// about 22 MB a step. Only the drafter reads these weights; the target
/// verifies every proposal with its own weights, so committed tokens are
/// unchanged and only which drafts are proposed can change (the same rule
/// as the 4-bit draft head, `DARKBLOOM_QWEN4_MTP_DRAFT_HEAD_BITS`).
///
/// The hyper-connection weights stay at 8 bits: the folded HC kernels
/// (`hc_qdot_regs`) are 8-bit only. The q/k/v/indexer projections move
/// together so the QSA projection fold (same bits for all four) still runs.
///
/// `DARKBLOOM_QWEN4_MTP_LAYER_REQUANT=0` or `DARKBLOOM_QWEN4_MTP_LAYER_BITS`:
/// unset = 4 for `qwen4_moe` targets, off otherwise; `4`, `5` or `6` = that
/// width; `0/off/false/no` = keep the checkpoint's 8-bit projections. Read once.
enum Qwen4ExpMTPLayerRequant {
    static let groupSize = 64

    static let bitsOverride: Int?? = {
        let env = ProcessInfo.processInfo.environment
        if let rawKill = env["DARKBLOOM_QWEN4_MTP_LAYER_REQUANT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            ["0", "off", "false", "no"].contains(rawKill)
        {
            return .some(nil)
        }
        guard let raw = env["DARKBLOOM_QWEN4_MTP_LAYER_BITS"]
        else { return nil }
        let value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if ["0", "off", "false", "no"].contains(value) { return .some(nil) }
        guard let bits = Int(value), [4, 5, 6].contains(bits) else { return nil }
        return .some(bits)
    }()

    static func resolvedBits(modelType: String, override: Int??) -> Int? {
        if let override { return override }
        return modelType.hasPrefix("qwen4_moe") ? 4 : nil
    }

    /// Leaf paths inside the MTP module that are re-quantized.
    static let layerSuffixes = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "self_attn.indexer.index_qk_proj",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    ]

    static func isSelected(_ path: String) -> Bool {
        if path == "fc_embedding" || path == "fc_hidden" { return true }
        guard path.hasPrefix("layers.") else { return false }
        return layerSuffixes.contains { path.hasSuffix("." + $0) }
    }

    /// Re-quantizes the selected plain affine `QuantizedLinear` leaves of
    /// `module` (wider than `bits`, no bias) and returns how many changed.
    @discardableResult
    static func apply(to module: Module, modelType: String) -> Int {
        guard let bits = resolvedBits(modelType: modelType, override: bitsOverride) else {
            return 0
        }
        var updates: [(String, Module)] = []
        for (path, leaf) in module.leafModules().flattened() where isSelected(path) {
            guard let q = leaf as? QuantizedLinear,
                ObjectIdentifier(type(of: q)) == ObjectIdentifier(QuantizedLinear.self),
                q.mode == .affine, q.bias == nil, bits < q.bits,
                let biases = q.biases
            else { continue }
            let width = q.weight.dim(1) * 32 / q.bits
            guard width % groupSize == 0 else { continue }
            let dense = dequantized(
                q.weight, scales: q.scales, biases: biases,
                groupSize: q.groupSize, bits: q.bits, mode: .affine)
            let r = quantized(dense, groupSize: groupSize, bits: bits, mode: .affine)
            guard let rb = r.biases else { continue }
            eval(r.wq, r.scales, rb)
            let replacement = QuantizedLinear(
                weight: r.wq, bias: nil, scales: r.scales, biases: rb,
                groupSize: groupSize, bits: bits, mode: .affine)
            replacement.freeze()
            updates.append((path, replacement))
        }
        if !updates.isEmpty {
            module.update(modules: ModuleChildren.unflattened(updates))
        }
        return updates.count
    }
}
