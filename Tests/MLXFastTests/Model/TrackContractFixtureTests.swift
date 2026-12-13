import Foundation
import MLXFastCore
import Testing

@Test("the fixture names qwen4-35b-a3b-mlx-v1 and both serial and mtp modes")
func fixtureNamesTheTrack() throws {
    let object = try trackContractObject()
    #expect(object["schema_version"] as? Int == 1)
    #expect(object["track_id"] as? String == "qwen4-35b-a3b-mlx-v1")
    #expect(object["benchmark_name"] as? String == "mlxfast-qwen4-35b-a3b")
    #expect(object["runner_name"] as? String == "qwen4_moe")
    #expect(object["allowed_modes"] as? [String] == ["serial", "mtp"])
    #expect(object["kv_backend"] as? String == "paged")
    #expect(object["scored_batch_size"] as? Int == 1)
    #expect(object["decode_speedup_floor"] as? Double == 0.95)
    #expect(object["prefill_speedup_floor"] as? Double == 0.95)
    #expect(object["score_decode_weight"] as? Double == 0.75)
    #expect(object["score_prefill_weight"] as? Double == 0.25)
}

@Test("the target is pinned to mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a053")
func targetIsThePinnedCheckpoint() throws {
    let object = try trackContractObject()
    let target = try #require(object["target"] as? [String: Any])
    #expect(target["upstream_model_id"] as? String == "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
    #expect(target["base_model_id"] as? String == "Qwen/Qwen4-35B-A3B")
    #expect(target["quantized_model_id"] as? String == "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
    #expect(target["upstream_revision"] as? String == "1818a053e7a73515b84be7661dd628c4db7e375f")
    #expect(target["architecture"] as? String == "Qwen4MoeForConditionalGeneration")
    #expect(target["model_type"] as? String == "qwen4_moe")
    #expect(target["text_model_type"] as? String == "qwen4_moe_text")
    #expect(isHex40(target["upstream_revision"]))
}

@Test("Darkbloom v0.10.23 vendored revisions are pinned")
func darkbloomRevisionsArePinned() throws {
    let object = try trackContractObject()
    #expect(object["d_inference_revision"] as? String == "078b094a04")
    #expect(object["mlx_swift_revision"] as? String == "b1c94d29c5ddff16838fdc25b83fbe8fde48b3e8")
    #expect(object["mlx_swift_lm_revision"] as? String == "0abe55cab0bcc5227510dc30e73a344fd617296e")
    #expect(isHex40(object["mlx_swift_revision"]))
    #expect(isHex40(object["mlx_swift_lm_revision"]))
}

@Test("compiled golden pin matches the fixture target")
func compiledGoldenPinMatchesTarget() throws {
    let object = try trackContractObject()
    let target = try #require(object["target"] as? [String: Any])
    #expect(MLXFastConstants.referenceModelRepository == target["upstream_model_id"] as? String)
    #expect(MLXFastConstants.referenceModelRepository == target["quantized_model_id"] as? String)
    #expect(MLXFastConstants.referenceModelRevision == target["upstream_revision"] as? String)
    #expect(MLXFastConstants.requiredGoldenModelType == "qwen4_moe")
    #expect(!ReferenceModelPin.pinned.isPending)
}

@Test("target geometry matches Qwen4-35B-A3B-oQ4e-mtp config.json")
func targetGeometryMatchesConfigFixture() throws {
    let configData = try Data(contentsOf: targetConfigFixtureURL)
    #expect(sha256Hex(configData) == targetConfigSHA256)

    let object = try trackContractObject()
    let target = try #require(object["target"] as? [String: Any])
    let text = try targetTextConfigObject()

    for key in [
        "num_hidden_layers", "hidden_size", "vocab_size",
        "num_attention_heads", "num_key_value_heads", "head_dim",
        "num_experts_per_tok",
    ] {
        #expect(target[key] as? Int == text[key] as? Int, "target.\(key) mismatch")
    }
    #expect(target["n_routed_experts"] as? Int == text["num_experts"] as? Int)
    #expect(text["num_hidden_layers"] as? Int == 40)
    #expect(text["hidden_size"] as? Int == 2_048)
    #expect(text["vocab_size"] as? Int == 248_320)
    #expect(text["mtp_num_hidden_layers"] as? Int == 1)
}

@Test("embedded native 1-layer MTP drafter contract matches config.json and weights manifest")
func mtpDrafterContractMatchesConfigAndManifest() throws {
    let object = try trackContractObject()
    let mtpHead = try #require(object["mtp_head"] as? [String: Any])
    #expect(mtpHead["decoder"] as? String == "mtp")
    #expect(mtpHead["embedded"] as? Bool == true)
    #expect(mtpHead["sha256"] as? String == "8b37b80a1b6ca70af51114666b56654b6ad966e28e4726026a62cc227c457f86")
    #expect((mtpHead["bytes"] as? NSNumber)?.int64Value == 14_947_520_924)
    #expect(mtpHead["permitted_draft_depths"] as? [Int] == [1, 2, 3])

    let records = try targetManifestRecords()
    #expect(records.count == 13)
    let byPath = Dictionary(uniqueKeysWithValues: records.map { ($0.path, $0.sha256) })
    #expect(byPath["config.json"] == targetConfigSHA256)
    for shard in 1...7 {
        #expect(isHex64(byPath[String(format: "model-%05d-of-00007.safetensors", shard)]))
    }
}
