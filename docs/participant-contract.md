# Qwen 4 35B-A3B MLX — participant contract

This document states the contract for participants submitting to track
`qwen4-35b-a3b-mlx-v1`.

`benchmark.json` is the Yukon track manifest and
`fixtures/qwen4_35b_a3b_mlx_v1_track.json` is the track contract fixture. Both
are trusted files outside `editablePaths`; if prose here ever disagrees with
either file, the machine-readable files win.

## 1. Source of Truth

1. `benchmark.json`
2. `fixtures/qwen4_35b_a3b_mlx_v1_track.json`
3. `.github/workflows/benchmark.yml` and `.github/scripts/*`

## 2. Target Model & Pinned Checkpoint

The objective is to maximize single-stream (`batch_size = 1`, paged KV)
inference speed of **Qwen 4 35B-A3B** on Apple Silicon (M5 Max 128 GB).

| Property | Value |
| --- | --- |
| Upstream model | `Qwen/Qwen4-35B-A3B` (Apache-2.0) |
| Pinned public checkpoint | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a053e7a73515b84be7661dd628c4db7e375f` |
| Pin manifest | `fixtures/qwen4-weights.sha256` (13 files: 7 shards + 6 JSON configs, `35,216,050,447` bytes) |
| Config fixture | `fixtures/qwen4_35b_a3b_config.json` (byte-identical to checkpoint `config.json`) |
| Architecture | `qwen4_moe` / `qwen4_moe_text`: 40 layers (30 DeltaNet + 10 full attention), 256 routed experts (top-8), Per-Layer Embeddings (`memory`), hidden size `2048`, vocabulary `248320` |
| Speculative decoder | Embedded 1-layer native Lightning MTP (76 `mtp.*` tensors across shards 3, 4, 7; `14,947,520,924` bytes; provenance SHA-256 `8b37b80a1b6ca70af51114666b56654b6ad966e28e4726026a62cc227c457f86`), `decoder = "mtp"`, permitted draft depths `1..3` |
| Locked runtime flags | `DARKBLOOM_QWEN4_PLE_RESIDENCY=memory`, `DARKBLOOM_QWEN4_HC_PREFILL_NAX=1`, `DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK=1`, `DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS=2` |

See [`docs/qwen4-native-port.md`](qwen4-native-port.md) for architecture and
staging details.

## 3. Editable Surface & Byte Budget

`benchmark.json`'s `editablePaths` lists 4 entries:

1. `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen4Exp`
2. `Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`
3. `Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels`
4. `mtp-head.manifest.json` (optional)

Every file outside `editablePaths` is trusted and must match `origin/main`
identically.

| Cap | Value |
| --- | --- |
| `maxTotalBytes` | `15000000` (15 MB decimal; `at_rest + 8 MiB` standard, ~8.47 MB / 8.08 MiB headroom above the 6.53 MB baseline editable surface) |
| `maxFileBytes` | `524288` (512 KiB) |
| `maxGrowthBytes` | `262144` (256 KiB per submission) |

Disallowed inside `editablePaths`: symlinks, non-regular files, binary/archive
blobs (including NUL bytes), git metadata (`.gitattributes`, `.gitconfig`,
`.gitmodules`), and edits to `CMakeLists.txt` / `*.cmake`.

## 4. Pinned-Only Embedded MTP Head Policy

`qwen4-35b-a3b-mlx-v1` accepts `"source": "pinned"` only:

1. `tools/spec-declaration.sh validate --weights weights` verifies `source == "pinned"`, declared `sha256` against `fixtures/qwen4_35b_a3b_mlx_v1_track.json` (`8b37b80a...`), and the on-disk embedded `mtp.*` provenance digest (`14,947,520,924` bytes) across shards 3, 4, and 7.
2. `mlxfast-swift verify-mtp-head --weights weights` independently parses `mtp-head.manifest.json` through `Sources/MLXFastTrustedHarness/MTPHeadDeclaration.swift` and verifies the exact contract SHA-256 and on-disk embedded provenance.

Custom drafter weights, `"source": "remote"`, `"source": "in_branch"`,
`source_url`, `path`, or modifying checkpoint shards on disk are all refused.

### Target Weights vs. Drafter Rules

- **Target weights are frozen (`VIOLATION` if altered):** Target model weights,
  quantization parameters, scales, target `lm_head`, Per-Layer Embeddings
  (`PLE`), MoE experts, target logits, target verification, reserved-token
  masking (`248077..248319`), and committed tokens must remain 100% value-exact.
  Re-quantizing, pruning, or approximating **target** model weights (on disk or
  in memory) is forbidden. There is no automatic quantization exemption for
  Qwen 4 35B-A3B (`quantize(model:` calls in editable code are flagged for
  owner review).
- **On-load rule for any owner-approved drafter transform:**
  A re-quantization happens ON LOAD, in memory inside
  `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen4Exp`, leaving the staged
  checkpoint untouched on disk.
- **Drafter-side optimizations:** Optimizations strictly on the speculative
  drafter / proposal path are permitted only while target verification, target
  logits, and committed tokens stay 100% value-exact.
- **Promotion threshold:** Submissions must exceed the incumbent official score
  by at least `50 bps` (`+0.5%`, `minScoreImprovementBips: 50`) to promote.

## 5. Verification & Isolation

- Ranked runs execute inside `sandbox-exec` (`tools/seatbelt-profile.py`) on
  isolated M5 Max 128 GB boxes with no network egress and read denials on all
  evaluator-only paths (`MLXFAST_QWEN38_GOLDEN_DIR`, calibration bands,
  reference workspace, `benchd`).
- Trusted pipeline scripts (`tools/ranked-box-preflight.sh`,
  `tools/qwen4-35b-a3b-measure-and-score.sh`, `tools/resident-up.sh`,
  `tools/stage-bench-worker.sh`) are outside `editablePaths` and cannot be
  modified by submissions.
