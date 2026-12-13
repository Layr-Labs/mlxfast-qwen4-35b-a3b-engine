import CryptoKit
import Foundation
import MLXFastCore
import Testing

/// Fixture locations and pins for `qwen4-35b-a3b-mlx-v1`.
let trackGoldenSentinel = "QWEN4-35B-A3B-MLX-V1-PENDING-ORGANIZER"

/// SHA-256 of `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` @ `1818a053e7a73515b84be7661dd628c4db7e375f`'s `config.json`.
let targetConfigSHA256 =
    "bdbe3b2d72d1a5b32b0b11a5a71ab9330631c150ce9cdf7b1cbd3731efed9066"

private let repositoryRoot = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent()
    .deletingLastPathComponent()
    .deletingLastPathComponent()
    .deletingLastPathComponent()

let trackContractURL = repositoryRoot
    .appendingPathComponent("fixtures/qwen4_35b_a3b_mlx_v1_track.json")

let targetConfigFixtureURL = repositoryRoot
    .appendingPathComponent("fixtures/qwen4_35b_a3b_config.json")

let targetManifestURL = repositoryRoot
    .appendingPathComponent("fixtures/qwen4-weights.sha256")

let headDeclarationURL = repositoryRoot
    .appendingPathComponent("mtp-head.manifest.json")

func jsonObject(at url: URL, describedAs description: String) throws -> [String: Any] {
    guard let object = try JSONSerialization.jsonObject(
        with: try Data(contentsOf: url)
    ) as? [String: Any] else {
        throw MLXFastError.invalidInput("\(description) must be a JSON object")
    }
    return object
}

func trackContractObject() throws -> [String: Any] {
    try jsonObject(at: trackContractURL, describedAs: "the track contract fixture")
}

func targetConfigObject() throws -> [String: Any] {
    try jsonObject(at: targetConfigFixtureURL, describedAs: "the target config fixture")
}

func targetTextConfigObject() throws -> [String: Any] {
    let config = try targetConfigObject()
    return try #require(
        config["text_config"] as? [String: Any],
        "the target config fixture carries no text_config")
}

struct WeightManifestRecord: Equatable {
    let sha256: String
    let bytes: Int64
    let path: String
}

func targetManifestRecords() throws -> [WeightManifestRecord] {
    let text = try String(contentsOf: targetManifestURL, encoding: .utf8)
    return try text.split(separator: "\n").compactMap { rawLine -> WeightManifestRecord? in
        let line = rawLine.trimmingCharacters(in: .whitespaces)
        guard !line.isEmpty, !line.hasPrefix("#") else { return nil }
        let fields = line.split(separator: " ", maxSplits: 2, omittingEmptySubsequences: true)
        guard fields.count == 3, let byteCount = Int64(fields[1]), byteCount > 0 else {
            throw MLXFastError.invalidInput(
                "manifest record is not <sha256> <bytes> <path>: \(line)")
        }
        return WeightManifestRecord(
            sha256: String(fields[0]),
            bytes: byteCount,
            path: String(fields[2]).trimmingCharacters(in: .whitespaces)
        )
    }
}

func sha256Hex(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

func isHex64(_ value: Any?) -> Bool {
    guard let text = value as? String, text.count == 64 else { return false }
    return text.allSatisfy { $0.isHexDigit && !$0.isUppercase }
}

func isHex40(_ value: Any?) -> Bool {
    guard let text = value as? String, text.count == 40 else { return false }
    return text.allSatisfy { $0.isHexDigit && !$0.isUppercase }
}
