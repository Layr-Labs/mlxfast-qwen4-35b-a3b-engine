# Third-Party Notices

This repository's own code is licensed per the top-level `LICENSE` file. No
model weights or hidden goldens are distributed inside this repository —
checkpoint artifacts are staged externally and verified against
`fixtures/qwen4-weights.sha256`.

## Model artifact

| Artifact | Upstream | License |
|---|---|---|
| `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` @ `1818a053e7a73515b84be7661dd628c4db7e375f` (mixed-precision oQ4e + embedded 1-layer native MTP drafter) | `Qwen / mlx-community` | Apache-2.0 |

## Vendored trees (Darkbloom `d-inference` `v0.10.23` + `mlx-swift-lm` `#587`/`#588` cut)

`Vendor/mlx-swift` and `Vendor/mlx-swift-lm` are plain file copies (never git
submodules), because `benchmark.json`'s `editablePaths` names bytes inside
`Vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen4Exp`,
`Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`, and
`Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels`.
`Vendor/mlx-swift-lm/Libraries/MLXRunners/` remains outside `editablePaths`
(trusted boundary).

Upstream base pins match `fixtures/qwen4_35b_a3b_mlx_v1_track.json` and
`README.md` (`Layr-Labs/d-inference` @ `078b094a04`, Release `v0.10.23`, plus
`Layr-Labs/mlx-swift-lm` PRs `#587` and `#588` on `main`):

| Path in this repo | Upstream repository | Upstream commit | Vendored tree SHA-1 (this repo) |
|---|---|---|---|
| `Vendor/mlx-swift` | `Layr-Labs/mlx-swift` | `b1c94d29c5ddff16838fdc25b83fbe8fde48b3e8` | `e184638ad28ee4725faa1ff0ff3890428254dd0d` (plain copy; `.git` stripped) |
| `Vendor/mlx-swift/Source/Cmlx/mlx` | `Layr-Labs/mlx` (MLX 0.32.5) | `72dffa2dbbdce95601fd84f5e8b6d7b4ec97a11b` | `0a24e54da23173e6f1c1a90e2a357744ff717674` |
| `Vendor/mlx-swift/Source/Cmlx/mlx-c` | `Layr-Labs/mlx-c` | `2ac897e34495c924f9cecfa93fffaf4316bbcb91` | `a6271be1750d571ab51d77f23f213fa7ebb42dd5` |
| `Vendor/mlx-swift-lm` | `Layr-Labs/mlx-swift-lm` | `0abe55cab0bcc5227510dc30e73a344fd617296e` | Adapted locally (initial cut `ce9c6318b6e7aaea4aea2d1b8d44375769f439c1` in `5161ef8`; hardened `MLXRunners` tree `bd4b6cf14b116bc653843992d5e8cb2b971af339`) |

### `mlx-swift` local path override

In `Vendor/mlx-swift-lm/Package.swift`, the `mlx-swift` dependency is
intentionally overridden to the vendored local path `../mlx-swift`
(`Layr-Labs/mlx-swift` @ `b1c94d29c5ddff16838fdc25b83fbe8fde48b3e8`), matching
`Layr-Labs/d-inference` @ `078b094a04` (`v0.10.23`) so SwiftPM builds offline
against the exact Metal/MLX core shipped in `Vendor/mlx-swift`.

### Engine-local additions on top of `Vendor/mlx-swift-lm` (`0abe55ca`)

Four minimal harness additions sit on top of `Layr-Labs/mlx-swift-lm` @
`0abe55cab0bcc5227510dc30e73a344fd617296e`:

1. `Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/MTPContractsV2.swift`: record-only `CBv2MTPRoundAuditRecord`, bounded 8,192-entry ring `CBv2MTPRoundAuditLog`, and `seedRounds` counter.
2. `Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/CBv2MTPRoundDriver.swift`: records per-round audit entries under the existing metrics lock.
3. `Libraries/MLXLMCommon/ContinuousBatchingV2/MTP/EngineLoopV2+MTPFinalize.swift`: passes `(requestID, drafted, accepted, committed)` at finalize.
4. `Libraries/MLXRunners/` + `Tests/MLXRunnersTests/` + `Package.swift` product/targets: trusted Engine Protocol v1 `BenchWorker` boundary and tokenizer-free `Qwen4Runner` / `Qwen4PagedStepper` (wrapping Darkbloom's native `Qwen4ExpModel` + `Qwen4ExpInlineMTPAssistant`, single-pass embedded MTP provenance hashing, and `[0, 248320)` token bounds enforcement).

### Numerical note (`use_qmm_nax_splitk`)

`Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/quantized.cpp` (`72dffa2d`)
keeps `use_qmm_nax_splitk` enabled for transposed `mode == "affine"` projections
with biases. For the pinned `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` checkpoint
(native NVFP4 + MXFP8 + BF16), affine quantized projections are not used.

## Swift package dependencies

- `huggingface/swift-transformers`, `huggingface/swift-huggingface`, `huggingface/swift-jinja` (Apache-2.0)
- Apple `swift-*` packages (`argument-parser`, `algorithms`, `collections`, `crypto`, `log`, `nio`, `numerics`, `syntax`, `system`, etc.) (Apache-2.0)
- `hummingbird-project/hummingbird`, `swift-server/async-http-client`, `swift-server/swift-service-lifecycle` (Apache-2.0)
- `ibireme/yyjson`, `mattt/EventSource` (MIT)
- `macmon` (<https://github.com/vladkens/macmon>, MIT) — staged externally on the ranked M5 Max host for thermal gating.
