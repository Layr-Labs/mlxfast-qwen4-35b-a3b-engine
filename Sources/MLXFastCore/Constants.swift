public enum MLXFastConstants {
    // qwen4-35b-a3b-mlx-v1 track identity (`qwen4-35b-a3b-mlx-v1`).
    //
    // Target: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` @
    // `1818a053e7a73515b84be7661dd628c4db7e375f` (ungated public HF Apache-2.0;
    // 7/7 weight shards + 6/6 JSON configs byte-identical to R2 `2026-12-04-r2`
    // and Dark Bloom `v0.10.23`), pinned file by file in
    // `fixtures/qwen4-weights.sha256`.
    //
    // Hybrid GDN + QSA sparse MoE tower (40 layers: 30 linear_attention GDN +
    // 10 full_attention QSA, 256 routed experts, top-8, 20.5B Per-Layer N-gram
    // Embedding [PLE], vocab 248,320 with reserved-token mask 248,077..248,319)
    // with embedded 1-layer native Lightning MTP drafter (`76` `mtp.*` tensors
    // across pinned shards `model-00003`, `model-00004`, `model-00007`,
    // `maxDraft=3`, exact verification).
    public static let pendingOrganizerSentinel = "QWEN4-35B-A3B-MLX-PENDING-ORGANIZER"
    public static let referenceModelRepository = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
    public static let referenceModelRevision = "1818a053e7a73515b84be7661dd628c4db7e375f"
    public static let referenceModelName = "qwen4-35b-a3b-target"
    public static let defaultReferencePath = "reference_weights/qwen4-35b-a3b-target"
    public static let defaultWeightsPath = "weights"
    public static let defaultGoldenPath = "correctness_golden.json"
    public static let defaultScorePath = "score.json"
    public static let defaultLocalIterateScorePath = "score.local-iterate.json"

    // Model identity every golden must declare in its `model_type` key.
    public static let requiredGoldenModelType = "qwen4_moe"

    // Frozen geometry of the target tower (`fixtures/qwen4_35b_a3b_config.json`).
    public static let vocabSize = 248_320
    public static let hiddenSize = 2_048
    public static let numHiddenLayers = 40

    public static let correctnessPromptTokens = 512
    public static let correctnessSteps = 64
    public static let correctnessTopLogits = 8
    public static let correctnessLogitTieTolerance = 1e-6
    public static let correctnessMaxAnchorContextTokens = 1_024
    public static let correctnessMaxFreeRunSteps = 256
    public static let correctnessMaxBehaviorPromptTokens = 2_048
    public static let correctnessMaxBehaviorSteps = 128
    public static let correctnessGPQACaseCount = 9
    public static let correctnessGPQAMaxNewTokens = 128
    public static let semanticGPQACaseCount = 9
    public static let semanticGPQAMaxNewTokens = 128
    public static let semanticGPQAMinPassCount = 7

    public static let benchmarkPrefillPromptTokens = 512
    public static let benchmarkDecodeSteps = 128
    public static let localIterateBenchmarkDecodeSteps = benchmarkDecodeSteps
    public static let localSubmitBenchmarkDecodeSteps = 1023
    public static let localSubmitBenchmarkRepeats = 1
    public static let benchmarkDecodeSeedTokens = 512
    public static let benchmarkPrefillWarmupRuns = 0
    public static let benchmarkPrefillTimedRuns = 1

    public static let prefillBandUpTolerance = 0.03
    public static let prefillBandDownTolerance = 0.03
    public static let decodeBandUpTolerance = 0.01
    public static let decodeBandDownTolerance = 0.025

    // Local-mode placeholder estimates until M5 Max 128 GB calibration pins live values.
    public static let officialBaselinePrefillSecondsPerToken = 0.000332
    public static let officialBaselineDecodeSecondsPerToken = 0.007888
    public static let scorePrefillWeight = 0.25
    public static let scoreDecodeWeight = 0.75
    public static let scorePrefillSpeedupFloor = 0.95
    public static let scoreDecodeSpeedupFloor = 0.95

    // Pinned checkpoint totals ~35.24 GB across 7 shards + JSON metadata.
    public static let defaultMaxTransformedWeightsBytes = 44 * 1024 * 1024 * 1024
    public static let defaultMaxSubmissionSourceBytes = 256 * 1024 * 1024
    public static let publicDiagnosticSignificantFigures = 2
    public static let freeRunMaxConfiguredTotalTokens = 1_536
}
