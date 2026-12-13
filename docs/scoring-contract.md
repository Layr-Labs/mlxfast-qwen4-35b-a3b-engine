# Qwen 4 35B-A3B MLX — scoring contract

> Last checked against `fixtures/qwen4_35b_a3b_mlx_v1_track.json`,
> `benchmark.json`, and `tools/qwen4-35b-a3b-measure-and-score.sh`.

This page states how one ranked run of `qwen4-35b-a3b-mlx-v1` becomes a sealed
`score.json`. If prose here ever disagrees with the machine-readable files,
`fixtures/qwen4_35b_a3b_mlx_v1_track.json` / `benchmark.json` win.

## 1. Scoring Specification

| # | Axis | Contract | Source of truth |
| --- | --- | --- | --- |
| 1 | Formula | Each pair: `composite = prefill_gain ^ 0.25 * decode_gain ^ 0.75`, with `gain = control_leg_seconds_per_token / candidate_leg_seconds_per_token`. The score is the arithmetic mean of the 3 per-pair composites. | `fixtures/qwen4_35b_a3b_mlx_v1_track.json`; `benchmark.json` |
| 2 | Anchor | Live paired serial-control leg measured on `MLXFAST_BASELINE_WORKSPACE` in the same job, minutes apart from the candidate leg. | `tools/qwen4-35b-a3b-measure-and-score.sh` |
| 3 | Units & geometry | Single-stream (`batch_size = 1`), greedy decoding (`temperature = 0`), native paged KV. Ranked prompt geometry is `<= 4K` (`512` prefill seed tokens + `128` timed free-run decode tokens; `benchmark_decode_steps = 128`). | `fixtures/qwen4_35b_a3b_mlx_v1_track.json` |
| 4 | Speculative decoding | `main` ships serial (`enabled: false`, depth `0`). Submissions may enable the pinned embedded 1-layer native Lightning MTP drafter at depth `1`, `2`, or `3` (`exact acceptance`). | `mtp-head.manifest.json`; `tools/spec-declaration.sh` |
| 5 | Correctness gates | Pinned `benchd` binary gates: 100% exact token match on prefill token, decode seed token, and all 128 timed decode tokens against the pinned golden tape (with `DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK=1`, zero reserved tokens `248077–248319`), plus hidden teacher-forced conformance (`correctness_steps = 64`, `correctness_max_mismatch_fraction = 0.1`). Any binary gate failure seals `score: null` and `passed: false`. Separately, 100% value-exact target verification is enforced during manual organizer source review. | `fixtures/qwen4_35b_a3b_mlx_v1_track.json`; `benchd` |
| 6 | Estimator & trials | 3 pairs per ranked run (6 legs total: 3 serial-control legs + 3 candidate legs). Calibration: 3 passes per live golden (`calibration_max_cv_percent = 1.0%`). | `fixtures/qwen4_35b_a3b_mlx_v1_track.json`; `tools/calibrate-box.sh` |
| 7 | Floors & health band | `prefill_speedup_floor = 0.95`, `decode_speedup_floor = 0.95`. Serial-control leg health band: `<= mean * 1.05` (prefill), `<= mean * 1.03` (decode), with per-phase `50 C` GPU cool gate. | `fixtures/qwen4_35b_a3b_mlx_v1_track.json`; `tools/ranked-box-preflight.sh` |

## 2. Locked Baseline Environment

Both control and candidate legs run with the locked Darkbloom `v0.10.23` flags:

- `MLXFAST_MAX_WEIGHTS_BYTES=47244640256` (44 GiB checkpoint cap covering Qwen 4's `35,216,050,447`-byte mixed-precision `oQ4e-mtp` weights)
- `DARKBLOOM_QWEN4_PLE_RESIDENCY=memory`
- `DARKBLOOM_QWEN4_HC_PREFILL_NAX=1`
- `DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK=1`
- `DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS=2`
