import Foundation
import MLXFastCore

/// Tensor namespaces of the pinned Qwen 4 35B-A3B checkpoint
/// (`model_type` "qwen4_moe" / "qwen4_moe_text",
/// `mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a053e7a73515b84be7661dd628c4db7e375f`).
///
/// The text tower lives under `model.language_model.*`, `language_model.*`,
/// `model.*`, `lm_head.*`, and the embedded 1-layer native Lightning MTP
/// drafter lives under `mtp.*` (or `model.mtp.*` / `language_model.mtp.*`).
/// Vision tensors (`visual.*`, `model.visual.*`, `vision_tower.*`,
/// `model.vision_*`) carried beside the text tower in the pinned 7 shards are
/// validated and passed through byte-identical so the runtime verifies the
/// exact pinned checkpoint shards (and filters vision tensors at load).
enum Qwen4CheckpointLayout {
    static let modelTypes: Set<String> = ["qwen4_moe", "qwen4_moe_text"]

    static let textTowerPrefixes = [
        "model.language_model.", "language_model.", "model.", "lm_head.",
    ]
    static let mtpPrefixes = [
        "mtp.", "model.mtp.", "language_model.mtp.", "model.language_model.mtp.",
    ]
    static let visionPrefixes = [
        "visual.", "model.visual.",
        "model.vision_tower.", "model.vision_adapter.", "model.vision_projection.",
        "vision_tower.", "vision_adapter.", "vision_projection.",
    ]

    static func isMTPKey(_ key: String) -> Bool {
        mtpPrefixes.contains { key.hasPrefix($0) }
    }

    static func isTextTowerKey(_ key: String) -> Bool {
        textTowerPrefixes.contains { key.hasPrefix($0) } && !isVisionKey(key) && !isMTPKey(key)
    }

    static func isVisionKey(_ key: String) -> Bool {
        visionPrefixes.contains { key.hasPrefix($0) }
    }

    static func isSelectedKey(_ key: String) -> Bool {
        isTextTowerKey(key) || isMTPKey(key) || isVisionKey(key)
    }

    static func validateIndexKeys<Keys: Sequence>(_ keys: Keys) throws
    where Keys.Element == String {
        var textTensorCount = 0
        for key in keys {
            if isTextTowerKey(key) {
                textTensorCount += 1
            } else if !isVisionKey(key) && !isMTPKey(key) {
                throw MLXFastError.invalidInput(
                    "qwen4_moe checkpoint tensor \(key) is outside the text tower, embedded MTP, and vision namespaces"
                )
            }
        }
        guard textTensorCount > 0 else {
            throw MLXFastError.invalidInput(
                "qwen4_moe checkpoint index contains no text tower tensors"
            )
        }
    }
}
