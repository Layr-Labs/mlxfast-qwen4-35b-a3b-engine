# Qwen 4 35B-A3B Native Swift MLX Port Notes (`qwen4-35b-a3b-mlx-v1`)

## 1. Vendored Baseline (`v0.10.23`)

This repository is a clean plain-vendored cut (zero submodules, zero nested `.git` directories) matching Darkbloom `v0.10.23` (`Layr-Labs/d-inference#2956` `078b094a04` / merged `dev` `0ad276ec1157`):

- `Vendor/mlx-swift-lm` @ `0abe55cab0bcc5227510dc30e73a344fd617296e` (`#587` + `#588` on `main`), with all 67 `Qwen4Exp*.swift` files organized under `Libraries/MLXLLM/Models/Qwen4Exp/` so the editable model surface is a single clean directory entry in `benchmark.json`.
- `Vendor/mlx-swift` @ `b1c94d29c5ddff16838fdc25b83fbe8fde48b3e8` (nested `Layr-Labs/mlx@72dffa2dbbdce95601fd84f5e8b6d7b4ec97a11b` and `Layr-Labs/mlx-c@2ac897e34495c924f9cecfa93fffaf4316bbcb91`).

## 2. Tokenizer-Free `Qwen4Runner`

`mlx-community/Qwen4-35B-A3B-oQ4e-mtp@1818a053e7a73515b84be7661dd628c4db7e375f` is ungated and byte-identical on all 7 weight shards + 6 JSON config files to the internal `2026-12-04-r2` release, and carries no `tokenizer.json`. Because `benchd` supplies raw integer token IDs over Engine Protocol v1.1, `Qwen4Runner` installs `RawTokenIDTokenizerLoader` and never loads a Hugging Face tokenizer from the checkpoint directory.

## 3. Metal Header Bundle Staging

Qwen 4's native Metal kernels compile against `gemm.metal`, `quantized_utils.metal`, and `quantized.metal` inside `mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/`. Both `Sources/BenchWorker/main.swift` and `Qwen4Runner.load(...)` call `try Qwen4ExpMetalHeaders.validateResources()` before model initialization, and `tools/stage-bench-worker.sh` stages `mlx-swift-lm_MLXLMCommon.bundle` alongside `.build/release/bench-worker`, `mlx.metallib`, `mlx.metallib.fingerprint`, and `pagedattention.metal`.

## 4. Embedded 1-Layer Native MTP Provenance

Unlike separate-file drafter tracks, Qwen 4's 76 `mtp.*` tensors are embedded inside 3 of the 7 pinned checkpoint shards (`model-00003-of-00007.safetensors`, `model-00004-of-00007.safetensors`, `model-00007-of-00007.safetensors`, totaling `14,947,520,924` bytes). Both `RunnerCheckpoint.provenance(ofEmbeddedHeadAt:)` and `MTPHeadDeclaration.embeddedProvenance(in:)` hash the ascending-sorted shard bytes followed by ascending-sorted `<tensor>\t<shard>\n` lines from `model.safetensors.index.json`, producing the pinned digest `8b37b80a1b6ca70af51114666b56654b6ad966e28e4726026a62cc227c457f86`.

## 5. Locked Runtime Environment

- `DARKBLOOM_QWEN4_PLE_RESIDENCY=memory` (explicitly bound via `Qwen4ExpPLEResidency.$requestedMode`)
- `DARKBLOOM_QWEN4_HC_PREFILL_NAX=1`
- `DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK=1` (masks reserved tokens `248077–248319`)
- `DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS=2`
