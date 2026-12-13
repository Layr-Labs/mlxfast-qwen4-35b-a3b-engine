# CI & Test Coverage (`qwen4-35b-a3b-mlx-v1`)

## 1. Workflow Jobs (`.github/workflows/benchmark.yml`)

| Job | Runner | What it enforces |
| --- | --- | --- |
| `surface-check` | `ubuntu-latest` | Extracts gate scripts & `benchmark.json` from `refs/remotes/origin/${DEFAULT_BRANCH}` (no `git merge-base --is-ancestor`, so queued submissions survive editable-only `main` promotions), enforces exact non-editable tree equality, overlays `editablePaths`, runs `tools/lint-benchmark-manifest.py --gitlink-targets report`, runs diff + whole-surface `submission-static-review-checks.sh` (`maxTotalBytes = 15,000,000`), and runs `tools/ci-workflow-egress-scan.sh`. |
| `ranked` | `[self-hosted, macOS, qwen4-35b-a3b-mlx-v1]` | Re-verifies protected-tip non-editable tree equality, checks runner env & reference workspace pin (including `mlx-swift-lm_MLXLMCommon.bundle` + `pagedattention.metal`), exports the 4 locked `DARKBLOOM_QWEN4_*` flags, runs `tools/ranked-box-preflight.sh` & `tools/ranked-box-hygiene.sh`, resolves pinned `benchd`, restores/builds worker + `mlx.metallib` + resource bundle, transforms weights inside `sandbox-exec`, validates embedded MTP provenance (`tools/spec-declaration.sh validate` + `mlxfast-swift verify-mtp-head`), checks GPU thermal sensor, runs paired `benchd iterate --mode official`, and uploads only `score.json`. |

## 2. Local / Pre-Merge Test Suites

- `swift test` — `MLXFastTests` + `Qwen4RunnerTests` (verifies `Qwen4Runner` registration for `qwen4_moe` / `qwen4_moe_text`, `Qwen4ExpMetalHeaders.validateResources()`, `decodeStepsBetweenChunks` default `2`, `MTPHeadDeclaration` embedded provenance verification, `SwiftTransform` `.qwen4` layout, `CheckpointIntakeView` 7-shard pin, and `benchmark.json` invariants).
- `python3 tools/lint-benchmark-manifest.py --gitlink-targets report`
- `./tools/test-bench-worker-staging.sh`
- `./tools/test-spec-declaration.sh`
- `./tools/test-submission-security.sh`
- `./tools/ci-workflow-egress-scan.sh`
