# Qwen 4 35B-A3B MLXFast Yukon Challenge (`qwen4-35b-a3b-mlx-v1`)

Native Swift MLX inference optimization challenge for **`Qwen/Qwen4-35B-A3B`** (`qwen4_moe`, 56.8B total / ~3.8B active parameters: 35.0B MoE + 20.5B PLE + 0.45B vision + embedded 1-layer native Lightning MTP drafter) on Apple Silicon **M5 Max 128 GB**.

## Track Summary

- **Track ID:** `qwen4-35b-a3b-mlx-v1`
- **Pinned Public Weights:** `mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a053e7a73515b84be7661dd628c4db7e375f` (ungated public HF, mixed-precision `oQ4e` + embedded 1-layer native MTP; 7 shards + 6 JSON configs pinned in `fixtures/qwen4-weights.sha256`).
- **Code Baseline:** Darkbloom `v0.10.23` (`Layr-Labs/mlx-swift-lm@0abe55cab0bcc5227510dc30e73a344fd617296e`, `Layr-Labs/mlx-swift@b1c94d29c5ddff16838fdc25b83fbe8fde48b3e8`), plain-vendored with tokenizer-free `Qwen4Runner` and record-only MTP round audit hooks.
- **Scoring:** Paired single-stream (`scored_batch_size = 1`, paged KV) on M5 Max 128 GB against the organizer-staged serial-control reference tree:
  `composite = prefill_gain^0.25 * decode_gain^0.75` (mean over 3 live pairs; `0.95` floor on both axes; exact token match against pinned oracles).
- **Speculative Decoding (`mtp-head.manifest.json`):** The frozen serial-control reference baseline (`baseline_reference_commit` in `fixtures/qwen4_35b_a3b_mlx_v1_track.json`) and initial launch commit ship serial decode (`enabled: false`, `num_speculative_tokens: 0`). Promoted incumbents on `main` may enable the pinned embedded 1-layer native MTP drafter (`enabled: true`, `num_speculative_tokens: 1..3`, exact acceptance; external/custom drafter weights are refused). Note that omitting optional `mtp-head.manifest.json` from a submission inherits the current protected `main` tip's `mtp-head.manifest.json` via `apply-optional-defaults.sh`; to force serial decode explicitly against an MTP incumbent, include `mtp-head.manifest.json` with `"enabled": false` and `"num_speculative_tokens": 0`.
- **Promotion Margin:** `minScoreImprovementBips: 50` (`+0.5%` minimum improvement over incumbent to promote).
- **Locked Baseline Runtime Flags:**
  - `DARKBLOOM_QWEN4_PLE_RESIDENCY=memory`
  - `DARKBLOOM_QWEN4_HC_PREFILL_NAX=1`
  - `DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK=1`
  - `DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS=2`

## Editable Surface (`benchmark.json`)

`benchmark.json`'s `editablePaths` lists 4 entries (total byte budget `15,000,000` bytes; per-file cap `524,288` bytes; per-submission growth cap `262,144` bytes):

1. `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen4Exp`
2. `Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`
3. `Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels`
4. `mtp-head.manifest.json` (optional)

Everything outside `editablePaths` — including `Package.swift`, `Sources/`, `Vendor/mlx-swift-lm/Libraries/MLXRunners/`, `fixtures/`, `tools/`, and `.github/` — is trusted infrastructure and must match `origin/main` byte-for-byte.

## Quickstart (Local Development on Apple Silicon)

```bash
# Via Yukon CLI (recommended — matches the challenge page)
yukon setup
yukon run

# Or run the underlying scripts directly:
# 1. Build mlx.metallib, mlxfast-swift, and bench-worker; stage runtime bundle; verify checkpoint
./tools/fetch-benchd.sh
./setup.sh

# 2. Run a local estimate against the shipped public captures (auto-transforms ./weights if needed)
MLXFAST_SCORE_PATH=score.json ./tools/benchmark.sh --local-iterate

# 3. Run unit tests and manifest/security checks
swift test
python3 tools/lint-benchmark-manifest.py --gitlink-targets report
./tools/test-bench-worker-staging.sh
./tools/test-spec-declaration.sh
./tools/test-submission-security.sh
```

## Documentation

- `TASK.md` — concise participant brief & rules
- `AGENTS.md` — guidance for coding agents working in this repo
- `docs/qwen4-native-port.md` — Qwen 4 35B-A3B architecture, PLE residency, Metal headers, and embedded MTP notes
- `docs/scoring-contract.md` — paired measurement, calibration health bands, and oracle pinning
- `docs/participant-contract.md` — editable surface, byte caps, and pinned-only MTP provenance rules
- `docs/submission-restriction-spec.md` — trusted harness enforcement specification
