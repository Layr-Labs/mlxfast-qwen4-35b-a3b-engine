# Task: Optimize `Qwen/Qwen4-35B-A3B` Native Swift MLX Inference

Maximize single-stream (`batch_size = 1`, paged KV) prefill and decode throughput for **`Qwen/Qwen4-35B-A3B`** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a053e7a73515b84be7661dd628c4db7e375f`) on **Apple M5 Max 128 GB** while preserving **exact greedy token parity** against the pinned reference oracles.

## Objective

```text
composite = prefill_gain^0.25 * decode_gain^0.75
```

- Measured live as a paired ratio against the organizer-staged serial-control baseline tree (`control_spt / candidate_spt`) averaged across 3 timed live prompts (`<= 4K` tokens).
- Both `prefill_gain >= 0.95` and `decode_gain >= 0.95` floors apply.
- Pinned `benchd` binary gates enforce 100% exact greedy token matches across all timed prompts (`DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK=1`, zero reserved tokens `248077–248319`) plus hidden teacher-forced conformance (`correctness_steps = 64`, `benchd` default `correctness_max_mismatch_fraction = 0.1`); separately, manual organizer source review enforces 100% value-exact target verification.

## Allowed Edits

Modify ONLY files inside `benchmark.json`'s `editablePaths`, which lists 4 entries:

- `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen4Exp/` — Qwen 4 MoE / DeltaNet / PLE / native MTP Swift implementation
- `Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2/` — paged KV engine loop, chunked prefill, and MTP round driver
- `Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels/` — MLX Metal shaders (rebuilt automatically into `mlx.metallib` when modified)
- `mtp-head.manifest.json` — enable/disable the pinned embedded 1-layer native MTP drafter (`enabled: true|false`, `num_speculative_tokens: 0..3`; `source` MUST remain `"pinned"`)

## Forbidden

- Modifying any file outside `editablePaths` (including `Package.swift`, `Sources/`, `MLXRunners/`, `fixtures/`, `tools/`, `.github/`)
- Introducing custom, external, or in-branch drafter weights (`source: "remote"`, `source: "in_branch"`, `source_url`, `path`)
- Modifying CMake files, adding symlinks/binary blobs/git metadata inside `editablePaths`, or exceeding byte budgets (`15,000,000` B total / `524,288` B per file / `262,144` B growth per submission)
- Network egress, reading hidden evaluator assets, or bypassing exact greedy acceptance
