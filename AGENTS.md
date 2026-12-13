# AGENTS.md — `mlxfast-qwen4-35b-a3b-engine`

Guidance for autonomous coding agents optimizing `qwen4-35b-a3b-mlx-v1`.

## Editable Surface

Only touch files inside `benchmark.json`'s `editablePaths`:
- `Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen4Exp`
- `Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`
- `Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels`
- `mtp-head.manifest.json`

Never edit `Package.swift`, `Sources/`, `Vendor/mlx-swift-lm/Libraries/MLXRunners/`, `fixtures/`, `tools/`, or `.github/` in a participant submission. Never edit `CMakeLists.txt` inside the Metal kernels directory.

## Key Architecture Details

- **Model:** `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, 40 layers: 30 DeltaNet linear-attention + 10 full-attention, 256 routed experts top-8, Per-Layer Embeddings in memory, embedded 1-layer native Lightning MTP head with 76 `mtp.*` tensors across shards 3, 4, and 7).
- **Locked Runtime Flags:** `DARKBLOOM_QWEN4_PLE_RESIDENCY=memory`, `DARKBLOOM_QWEN4_HC_PREFILL_NAX=1`, `DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK=1`, `DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS=2`.
- **Metal Resources:** `Qwen4ExpMetalHeaders.validateResources()` requires `mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/{gemm,quantized_utils,quantized}.metal` next to `.build/release/bench-worker` (staged automatically by `tools/stage-bench-worker.sh`).
- **MTP Speculative Decoding:** `mtp-head.manifest.json` defaults to serial (`enabled: false`, `num_speculative_tokens: 0`). Enabling `enabled: true` with `num_speculative_tokens: 1..3` activates exact-acceptance embedded 1-layer MTP (`maxDraft=3`).
- **Byte Budgets:** `maxTotalBytes = 15,000,000`, `maxFileBytes = 524,288`, `maxGrowthBytes = 262,144`.

## Verification Commands

```bash
swift test
python3 tools/lint-benchmark-manifest.py --gitlink-targets report
./tools/test-bench-worker-staging.sh
./tools/test-spec-declaration.sh
./tools/test-submission-security.sh
```
