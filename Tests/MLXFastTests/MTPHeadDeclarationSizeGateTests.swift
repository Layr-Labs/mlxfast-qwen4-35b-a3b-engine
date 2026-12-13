import Foundation
import MLXFastCore
@testable import MLXFastHarness
import Testing

// REQUANT-ONLY (David ruling, 2026-08-26): `pinned` is the ONLY source this
// track accepts. The two speculative heads are the organizer's own weights. A
// participant may declare a re-quantization of them and may not substitute
// weights of their own.
//
// WHAT THIS SUITE USED TO SAY, AND WHY IT FLIPPED. Under DECIDE-2 Q-B a
// bring-your-own head was gated by SIZE ONLY: `in_branch` and `remote` were
// accepted flows, a digestless head was fine, and the byte cap was the whole
// gate. Every one of those accept-cases is now a REFUSAL case, because the
// mechanism they exercised is retired. The tests are flipped rather than
// deleted: an accept-case turned refusal-case is the assertion that goes red if
// someone restores the source, where a deleted test is just silence.
//
// TWO LAYERS, ONE RULING. `benchmark.json` drops `mtp-head/` and `dflash-head/`
// from `editablePaths`, so head weights cannot RIDE IN a submission; this parser
// refuses the declarations that would ask the runner to GO AND GET some. Neither
// half is sufficient alone, so both land together.
//
// FIX-BAR / mutation to kill: restoring `case .remote` or `case .inBranch` to a
// non-throwing branch in `MTPHeadDeclaration.parse` must turn
// `inBranchSourceIsRefused` and `remoteSourceIsRefused` RED.

private let validDigest = String(repeating: "a", count: 64)

// 64 uppercase hex; parse lowercases a declared digest.
private let mixedCaseDigest = String(repeating: "Ab", count: 32)

private func refusalMessage(_ json: String) -> String {
    do {
        _ = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
        return "<accepted>"
    } catch let error as MLXFastError {
        return "\(error)"
    } catch {
        return "\(error)"
    }
}

// --- The retired sources are now named refusals -----------------------------

@Test
func inBranchSourceIsRefused() throws {
    // The bring-your-own-weights mode, in the exact shape that was ACCEPTED
    // before this ruling (safe path, positive bytes, under the 2 GiB cap).
    let json = #"{"source":"in_branch","path":"heads/mtp","bytes":1024}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    }
    let message = refusalMessage(json)
    #expect(message.contains("in_branch"), "the refusal must name the retired source: \(message)")
    #expect(message.contains("'pinned' only"), "the refusal must name what IS accepted: \(message)")
    // The refusal must explain WHY, and the reason is that a submission carries
    // no drafter weights at all. It used to say "the head rides in the pinned
    // target checkpoint", which was never true on this track: the pack declares
    // `mtp_num_hidden_layers: 0` and both drafters are separate pinned exports.
    #expect(
        message.contains("carries no drafter weights"),
        "the refusal must explain why: \(message)")
}

@Test
func remoteSourceIsRefused() throws {
    // The redirect mode. `source_url` was constrained to an `hf:`/`r2:` PREFIX
    // and nothing else -- no repository allowlist, no revision pin -- so any
    // acceptance here is an arbitrary-weights primitive the moment a fetcher
    // exists. It is refused before `source_url` is looked at.
    let json = #"{"source":"remote","source_url":"hf:acme/head@abc","bytes":2048}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    }
    let message = refusalMessage(json)
    #expect(message.contains("remote"), "the refusal must name the retired source: \(message)")
    #expect(message.contains("'pinned' only"), "the refusal must name what IS accepted: \(message)")
}

@Test
func aWellFormedRemoteRedirectIsStillRefused() throws {
    // THE NEGATIVE CONTROL THAT MATTERS. The old parser refused a remote
    // declaration only for a MALFORMED source_url. Prove the refusal is now
    // about the SOURCE and not about the URL's shape: a perfectly well-formed
    // `hf:` URL naming someone else's repository is refused just the same.
    let json =
        #"{"source":"remote","source_url":"hf:attacker/better-head@deadbeef","bytes":2048}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    }
    // And the organizer's OWN url is refused too: the rule is "pinned only",
    // not "pinned or a url we happen to like". This is the checked-in
    // declaration's former content.
    let organizerURL = "hf:mlx-community/gemma-4-26B-A4B-it-qat-assistant-4bit@bb94eae1"
    let organizerJSON =
        #"{"source":"remote","source_url":"\#(organizerURL)","bytes":247463936}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(
            data: Data(organizerJSON.utf8), origin: "test")
    }
}

@Test
func retiredSourcesAreRefused() throws {
    // This track has ONE speculative head, and it is embedded in the pinned
    // target checkpoint. A declaration that names a head of its own -- carried
    // in the branch, or fetched from anywhere -- is refused whatever it says.
    for json in [
        #"{"source":"in_branch","path":"heads/x","bytes":1024}"#,
        #"{"source":"remote","source_url":"hf:acme/head@abc","bytes":1024}"#,
    ] {
        #expect(throws: MLXFastError.self) {
            _ = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
        }
    }
}

@Test
func anUnknownSourceIsStillRefusedAsUnknown() throws {
    // The retired sources must not swallow the unknown-source diagnostic: a
    // typo is a different mistake from using a retired mode, and it should read
    // differently.
    let message = refusalMessage(#"{"source":"in-branch","path":"heads/mtp","bytes":1}"#)
    #expect(message.contains("unknown source"), "got: \(message)")
}

// --- Pinned declarations still parse, and the size gate still binds ----------

@Test
func pinnedSourceIsAccepted() throws {
    let json = #"{"source":"pinned"}"#
    let decl = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    #expect(decl.source == .pinned)
}

@Test
func pinnedDeclarationMayStateTheStagedSize() throws {
    // A re-quantized head is SMALLER than the shipped one, and stating the
    // expected size is how a participant records what the box should produce.
    // A stated size is accepted under the cap.
    let json = #"{"source":"pinned","bytes":123456789}"#
    let decl = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    #expect(decl.source == .pinned)
    #expect(decl.bytes == 123_456_789)
}

@Test
func statedSizeOverTheCapIsStillRefused() throws {
    // THE SIZE GATE SURVIVED THE NARROWING. Before this change the bytes check
    // was reachable only for a non-pinned source, so retiring those sources
    // would have made it dead code. It now binds on any STATED size.
    let overCap = MTPHeadDeclaration.defaultMaxBytes + 1
    let json = #"{"source":"pinned","bytes":\#(overCap)}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    }
}

@Test
func statedSizeOverALoweredCapIsStillRefused() throws {
    // A declaration may LOWER the cap; a stated size above the lowered
    // max_bytes still refuses.
    let json = #"{"source":"pinned","max_bytes":1000,"bytes":1001}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    }
}

@Test
func maxBytesAboveTrackCapStillRefused() throws {
    // The max_bytes ceiling (may lower, may not raise) is unchanged.
    let raised = MTPHeadDeclaration.defaultMaxBytes + 1
    let json = #"{"source":"pinned","max_bytes":\#(raised),"bytes":1}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    }
}

// --- Declared-digest passthrough is UNCHANGED (regression) ------------------

@Test
func pinnedHeadWithDeclaredDigestUnchanged() throws {
    // A declared digest is still PARSED AND CARRIED, and still verified against
    // nothing. That is not an oversight this change fixes -- see
    // docs/participant-contract.md section 4 and the PR that landed this
    // ruling: nothing in the repository binds staged head bytes to the
    // organizer's pinned digests at run time.
    let json = #"{"source":"pinned","sha256":"\#(validDigest)"}"#
    let decl = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    #expect(decl.source == .pinned)
    #expect(decl.sha256 == validDigest)
}

@Test
func declaredDigestIsLowercased() throws {
    let json = #"{"source":"pinned","sha256":"\#(mixedCaseDigest)","bytes":1024}"#
    let decl = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    #expect(decl.sha256 == mixedCaseDigest.lowercased())
    #expect(decl.bytes == 1024)
}

@Test
func absentManifestStaysPinnedDefault() throws {
    // A source-less manifest still means pinned, still requires no digest.
    let json = #"{}"#
    let decl = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    #expect(decl == MTPHeadDeclaration.pinnedDefault)
}

@Test
func theCheckedInMTPDeclarationParsesAndSelectsThePinnedHead() throws {
    let decl = try MTPHeadDeclaration.parse(
        contentsOf: URL(fileURLWithPath: "mtp-head.manifest.json"))
    #expect(decl.source == .pinned)
    #expect(decl.decoder == .mtp)
    #expect(decl.embedded == true)
    #expect(decl.specEnabled == false)
    #expect(decl.numSpeculativeTokens == 0)
    #expect(decl.sha256 == "8b37b80a1b6ca70af51114666b56654b6ad966e28e4726026a62cc227c457f86")
}

@Test
func pinnedHeadWithSourceURLOrPathIsRefused() throws {
    let withR2 = #"{"source":"pinned","source_url":"r2:bucket/head.safetensors"}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(data: Data(withR2.utf8), origin: "test")
    }
    let withPath = #"{"source":"pinned","path":"custom/mtp.safetensors"}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(data: Data(withPath.utf8), origin: "test")
    }
}

@Test
func verifyPinnedHeadEnforcesContractAndOnDiskEmbeddedSHA256() throws {
    let tmpDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("mtp-verify-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let shardA = Data("synthetic-shard-3-bytes".utf8)
    let shardB = Data("synthetic-shard-7-bytes".utf8)
    try shardA.write(to: tmpDir.appendingPathComponent("model-00003-of-00007.safetensors"))
    try shardB.write(to: tmpDir.appendingPathComponent("model-00007-of-00007.safetensors"))
    let indexJSON = """
    {
      "weight_map": {
        "language_model.model.embed_tokens.weight": "model-00001-of-00007.safetensors",
        "mtp.fc.weight": "model-00003-of-00007.safetensors",
        "mtp.norm.weight": "model-00007-of-00007.safetensors"
      }
    }
    """
    try Data(indexJSON.utf8).write(to: tmpDir.appendingPathComponent("model.safetensors.index.json"))

    let (digest, totalBytes) = try MTPHeadDeclaration.embeddedProvenance(in: tmpDir)
    #expect(totalBytes == Int64(shardA.count + shardB.count))

    let matchingJSON = #"{"source":"pinned","embedded":true,"sha256":"\#(digest)","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":3}}"#
    let matchingDecl = try MTPHeadDeclaration.parse(data: Data(matchingJSON.utf8), origin: "test")
    let report = try matchingDecl.verifyPinnedHead(
        contractSHA256: digest,
        contractBytes: totalBytes,
        contractEmbedded: true,
        weightsDirectory: tmpDir
    )
    #expect(report.verifiedSHA256 == digest)
    #expect(report.verifiedBytes == totalBytes)

    // Declared SHA mismatch against contract is refused
    let wrongDeclJSON = #"{"source":"pinned","embedded":true,"sha256":"\#(String(repeating: "0", count: 64))","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":3}}"#
    let wrongDecl = try MTPHeadDeclaration.parse(data: Data(wrongDeclJSON.utf8), origin: "test")
    #expect(throws: MLXFastError.self) {
        _ = try wrongDecl.verifyPinnedHead(
            contractSHA256: digest,
            contractBytes: totalBytes,
            contractEmbedded: true,
            weightsDirectory: tmpDir
        )
    }

    // Tampered on-disk embedded shard is refused even when declared SHA matches contract
    try Data("tampered-shard-3-bytes!".utf8).write(to: tmpDir.appendingPathComponent("model-00003-of-00007.safetensors"))
    #expect(throws: MLXFastError.self) {
        _ = try matchingDecl.verifyPinnedHead(
            contractSHA256: digest,
            contractBytes: totalBytes,
            contractEmbedded: true,
            weightsDirectory: tmpDir
        )
    }
}

// --- One decoder ----------------------------------------------------------------
//
// This track declares ONE decoder: the embedded 1-layer native MTP drafter (`mtp`).
// An absent decoder key is `mtp` at its 15 GiB cap (covering the 3 pinned shards),
// and `dflash` / `eagle` or any other name is refused by name.

@Test
func anAbsentDecoderKeyIsTheMTPDrafter() throws {
    let json = #"{"source":"pinned","spec":{"enabled":true,"num_speculative_tokens":1}}"#
    let decl = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    #expect(decl.decoder == .mtp)
    #expect(decl.maxBytes == 16_106_127_360)
}

@Test
func anMTPDeclarationIsAcceptedAtTheTrackCap() throws {
    let json = #"{"source":"pinned","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":3}}"#
    let decl = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    #expect(decl.decoder == .mtp)
    #expect(decl.maxBytes == 16_106_127_360)
}

@Test
func theDFlashSlotNameIsRefusedByName() throws {
    let json = #"{"source":"pinned","spec":{"decoder":"dflash","enabled":true,"num_speculative_tokens":3}}"#
    let message = refusalMessage(json)
    #expect(message.contains("unknown decoder 'dflash'"), "a dflash declaration was accepted: \(message)")
    #expect(message.contains("mtp"), "the refusal must name what IS declarable: \(message)")
}

@Test
func thePinnedDefaultAndTheAbsentDecoderAgree() throws {
    #expect(MTPHeadDeclaration.pinnedDefault.decoder == .mtp)
    #expect(MTPHeadDeclaration.pinnedDefault.maxBytes == 16_106_127_360)
    let serial = #"{"source":"pinned","spec":{"enabled":false,"num_speculative_tokens":0}}"#
    let decl = try MTPHeadDeclaration.parse(data: Data(serial.utf8), origin: "test")
    #expect(decl.decoder == .mtp)
    #expect(decl.source == .pinned)
    #expect(MTPHeadDeclaration.pinnedDefault.source == .pinned)
}

@Test
func theMTPHeadCapCannotBeRaised() throws {
    let json = #"{"source":"pinned","max_bytes":16106127361,"bytes":1}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    }
}

@Test
func anUnknownDecoderIsRefusedByName() throws {
    let json = #"{"source":"pinned","spec":{"decoder":"eagle"}}"#
    #expect(throws: MLXFastError.self) {
        _ = try MTPHeadDeclaration.parse(data: Data(json.utf8), origin: "test")
    }
}
