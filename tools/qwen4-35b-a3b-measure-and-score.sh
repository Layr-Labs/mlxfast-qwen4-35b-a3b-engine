#!/usr/bin/env bash
#
# qwen4-35b-a3b-measure-and-score.sh -- benchmark.json's benchmarkCommand /
# preSubmitCommand entry point for track qwen4-35b-a3b-mlx-v1.
#
# Drives `benchd iterate --mode official` -- the SOLE scored path -- against
# the track's LIVE goldens. Exports the 4 locked Qwen 4 Darkbloom v0.10.23
# runtime flags before spawning benchd / bench-worker residents.
#
# Usage:
#   ./tools/qwen4-35b-a3b-measure-and-score.sh                  # full measure + seal
#   ./tools/qwen4-35b-a3b-measure-and-score.sh --preflight-only # pre-GPU dry-run, no engine
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${SCRIPT_DIR}"

# Locked Darkbloom v0.10.23 Qwen 4 35B-A3B baseline runtime flags and weight cap.
# Forced unconditionally so caller environment overrides cannot weaken the
# official scoring contract (reserved-token mask, PLE residency, NAX, interleave)
# or let benchd fall back to its 25 GiB default cap (Qwen 4 checkpoint is 35.2 GB;
# 47244640256 = 44 GiB, matching MLXFastConstants.defaultMaxTransformedWeightsBytes).
export DARKBLOOM_QWEN4_PLE_RESIDENCY="memory"
export DARKBLOOM_QWEN4_HC_PREFILL_NAX="1"
export DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK="1"
export DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS="2"
export MLXFAST_MAX_WEIGHTS_BYTES="47244640256"

PREFLIGHT_ONLY=0
for arg in "$@"; do
  case "${arg}" in
    --preflight-only) PREFLIGHT_ONLY=1 ;;
    *)
      echo "qwen4-35b-a3b-measure-and-score.sh: unrecognized argument: ${arg}" >&2
      exit 2
      ;;
  esac
done

if ! command -v jq >/dev/null 2>&1; then
  echo "qwen4-35b-a3b-measure-and-score.sh: jq is required (it reads the fixture pins and trackId)." >&2
  exit 1
fi

BENCHD="$(python3 "${SCRIPT_DIR}/tools/pinned-benchd.py")"
if [[ ! -x "${BENCHD}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: benchd not found at ${BENCHD}." >&2
  echo "  fetch it: ./tools/fetch-benchd.sh   (resolves the dist channel, verifies the manifest)" >&2
  echo "  or set BENCHD to an existing binary." >&2
  exit 1
fi

CONTRACT="${SCRIPT_DIR}/fixtures/qwen4_35b_a3b_mlx_v1_track.json"
if [[ ! -f "${CONTRACT}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: track contract fixture missing: ${CONTRACT}" >&2
  exit 1
fi

MANIFEST_TRACK_ID="$(jq -r '.trackId // empty' "${SCRIPT_DIR}/benchmark.json" 2>/dev/null || true)"
if [[ -z "${MANIFEST_TRACK_ID}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: benchmark.json carries no trackId; benchd iterate requires MLXFAST_QWEN_MTP_TRACK_ID." >&2
  exit 1
fi
if [[ -n "${MLXFAST_QWEN_MTP_TRACK_ID:-}" && "${MLXFAST_QWEN_MTP_TRACK_ID}" != "${MANIFEST_TRACK_ID}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: MLXFAST_QWEN_MTP_TRACK_ID is set to '${MLXFAST_QWEN_MTP_TRACK_ID}' but benchmark.json trackId is '${MANIFEST_TRACK_ID}'; refusing mismatch." >&2
  exit 1
fi
export MLXFAST_QWEN_MTP_TRACK_ID="${MANIFEST_TRACK_ID}"

SPEC_DESC="$("${SCRIPT_DIR}/tools/spec-declaration.sh" describe)"
if [[ -d "${WEIGHTS_DIR:-${SCRIPT_DIR}/weights}" ]]; then
  "${SCRIPT_DIR}/tools/spec-declaration.sh" validate --weights "${WEIGHTS_DIR:-${SCRIPT_DIR}/weights}"
  if [[ -x "${SCRIPT_DIR}/.build/release/mlxfast-swift" ]]; then
    "${SCRIPT_DIR}/.build/release/mlxfast-swift" verify-mtp-head \
      --contract "${CONTRACT}" \
      --weights "${WEIGHTS_DIR:-${SCRIPT_DIR}/weights}" >/dev/null
  fi
else
  "${SCRIPT_DIR}/tools/spec-declaration.sh" validate
fi

GOLDEN_DIR="${MLXFAST_QWEN38_GOLDEN_DIR:-}"

if [[ "${PREFLIGHT_ONLY}" == "1" ]]; then
  armed="$(jq -r '.official_scoring_enabled // false' "${CONTRACT}")"
  if [[ "${armed}" != "true" ]]; then
    echo "qwen4-35b-a3b-measure-and-score.sh: preflight REFUSING -- fixtures/qwen4_35b_a3b_mlx_v1_track.json does not declare official_scoring_enabled: true (got '${armed}')." >&2
    echo "  benchd refuses to seal an official scoring artifact for an unarmed track; this dry-run mirrors that refusal." >&2
    exit 1
  fi
fi

LIVE_GOLDEN_NAMES=()
while IFS= read -r name; do
  LIVE_GOLDEN_NAMES+=("${name}")
done < <(jq -r '(.live_goldens // [])[]' "${CONTRACT}")
if [[ ${#LIVE_GOLDEN_NAMES[@]} -eq 0 ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: fixture declares no live_goldens; there is no golden to score over." >&2
  exit 1
fi

GOLDEN_BASENAMES=()
GOLDEN_SHA256S=()
GOLDEN_BYTES_LIST=()
SERIAL_GOLDEN_BASENAMES=()
SERIAL_GOLDEN_SHA256S=()
SERIAL_GOLDEN_BYTES_LIST=()
for name in "${LIVE_GOLDEN_NAMES[@]}"; do
  serial_base="${name}.golden.json"
  pool_entry="$(jq -c --arg base "/${serial_base}" \
    'first(.timed_prompt_pool[] | select(.r2_path | endswith($base)))' "${CONTRACT}")"
  if [[ -z "${pool_entry}" || "${pool_entry}" == "null" ]]; then
    echo "qwen4-35b-a3b-measure-and-score.sh: live golden '${name}' has no timed_prompt_pool entry (looked for an r2_path ending in /${serial_base})." >&2
    exit 1
  fi
  serial_sha="$(printf '%s' "${pool_entry}" | jq -r '.sha256 // empty')"
  serial_bytes="$(printf '%s' "${pool_entry}" | jq -r '.bytes // empty')"
  timed_base="${serial_base}"
  timed_sha="${serial_sha}"
  timed_bytes="${serial_bytes}"
  if [[ "${SPEC_DESC}" != "serial" ]]; then
    spec_entry="$(jq -c --arg k "${SPEC_DESC}" --arg n "${name}" '.live_golden_speculative[$k][$n] // empty' "${CONTRACT}")"
    if [[ -z "${spec_entry}" || "${spec_entry}" == "null" ]]; then
      echo "qwen4-35b-a3b-measure-and-score.sh: declared spec '${SPEC_DESC}' has no live_golden_speculative entry for live golden '${name}' in ${CONTRACT}; refusing rather than scoring against the serial oracle." >&2
      exit 1
    fi
    timed_base="$(printf '%s' "${spec_entry}" | jq -r '.r2_path // empty')"
    timed_base="${timed_base##*/}"
    timed_sha="$(printf '%s' "${spec_entry}" | jq -r '.sha256 // empty')"
    timed_bytes="$(printf '%s' "${spec_entry}" | jq -r '.bytes // empty')"
    if [[ -z "${timed_base}" || "${timed_base}" != *.golden.json ]]; then
      echo "qwen4-35b-a3b-measure-and-score.sh: live_golden_speculative['${SPEC_DESC}']['${name}'] names no *.golden.json (r2_path='${timed_base}')." >&2
      exit 1
    fi
    echo "qwen4-35b-a3b-measure-and-score.sh: declared spec ${SPEC_DESC}; timed oracle for ${name} is ${timed_base}" >&2
  fi
  if ! printf '%s' "${timed_sha}" | grep -Eq '^[0-9a-f]{64}$' \
    || ! printf '%s' "${timed_bytes}" | grep -Eq '^[1-9][0-9]*$'; then
    echo "qwen4-35b-a3b-measure-and-score.sh: live golden '${name}' is unarmed or malformed (sha256='${timed_sha}', bytes='${timed_bytes}')." >&2
    exit 1
  fi
  GOLDEN_BASENAMES+=("${timed_base}")
  GOLDEN_SHA256S+=("${timed_sha}")
  GOLDEN_BYTES_LIST+=("${timed_bytes}")
  SERIAL_GOLDEN_BASENAMES+=("${serial_base}")
  SERIAL_GOLDEN_SHA256S+=("${serial_sha}")
  SERIAL_GOLDEN_BYTES_LIST+=("${serial_bytes}")
done

WARMUP_GOLDEN_BASE=""
WARMUP_GOLDEN_SHA=""
WARMUP_GOLDEN_BYTES=""
if jq -e '.warmup_golden | type == "object"' "${CONTRACT}" >/dev/null 2>&1; then
  WARMUP_R2="$(jq -r '.warmup_golden.r2_path // "warmup-1.golden.json"' "${CONTRACT}")"
  WARMUP_GOLDEN_BASE="${WARMUP_R2##*/}"
  WARMUP_GOLDEN_SHA="$(jq -r '.warmup_golden.sha256 // empty' "${CONTRACT}")"
  WARMUP_GOLDEN_BYTES="$(jq -r '.warmup_golden.bytes // empty' "${CONTRACT}")"
  if [[ -z "${WARMUP_GOLDEN_BASE}" || "${WARMUP_GOLDEN_BASE}" != *.golden.json ]] \
    || ! printf '%s' "${WARMUP_GOLDEN_SHA}" | grep -Eq '^[0-9a-f]{64}$' \
    || ! printf '%s' "${WARMUP_GOLDEN_BYTES}" | grep -Eq '^[1-9][0-9]*$'; then
    echo "qwen4-35b-a3b-measure-and-score.sh: warmup_golden in ${CONTRACT} is malformed (base='${WARMUP_GOLDEN_BASE}', sha256='${WARMUP_GOLDEN_SHA}', bytes='${WARMUP_GOLDEN_BYTES}')." >&2
    exit 1
  fi
fi

if [[ "${PREFLIGHT_ONLY}" == "1" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: preflight -- arm gate OK (official_scoring_enabled: true), live goldens ${LIVE_GOLDEN_NAMES[*]}" >&2
  for i in "${!GOLDEN_BASENAMES[@]}"; do
    if [[ -n "${GOLDEN_DIR}" && -f "${GOLDEN_DIR}/${GOLDEN_BASENAMES[$i]}" ]]; then
      "${BENCHD}" validate-golden \
        --golden "${GOLDEN_DIR}/${GOLDEN_BASENAMES[$i]}" \
        --golden-sha256 "${GOLDEN_SHA256S[$i]}" \
        --golden-bytes "${GOLDEN_BYTES_LIST[$i]}" \
        --contract "${CONTRACT}"
    else
      echo "qwen4-35b-a3b-measure-and-score.sh: preflight -- live golden not staged (${GOLDEN_BASENAMES[$i]}); benchd re-verifies the {sha256, bytes} pin on the real run." >&2
    fi
  done
  if [[ -n "${WARMUP_GOLDEN_BASE}" ]]; then
    if [[ -n "${GOLDEN_DIR}" && -f "${GOLDEN_DIR}/${WARMUP_GOLDEN_BASE}" ]]; then
      "${BENCHD}" validate-golden \
        --golden "${GOLDEN_DIR}/${WARMUP_GOLDEN_BASE}" \
        --golden-sha256 "${WARMUP_GOLDEN_SHA}" \
        --golden-bytes "${WARMUP_GOLDEN_BYTES}" \
        --contract "${CONTRACT}"
    else
      echo "qwen4-35b-a3b-measure-and-score.sh: preflight -- warmup golden not staged (${WARMUP_GOLDEN_BASE}); benchd re-verifies its pin on the real run." >&2
    fi
  fi
  exit 0
fi

if [[ -z "${GOLDEN_DIR}" || ! -d "${GOLDEN_DIR}" ]]; then
  cat >&2 <<EOF
qwen4-35b-a3b-measure-and-score.sh: MLXFAST_QWEN38_GOLDEN_DIR is unset or missing.
  The live goldens (${GOLDEN_BASENAMES[*]}) are staged onto the box out of band
  (docs/scoring-contract.md) and this job holds no credential to fetch them.
EOF
  exit 1
fi

GOLDEN_ARGS=()
GOLDEN_PIN_ARGS=()
for i in "${!GOLDEN_BASENAMES[@]}"; do
  if [[ ! -f "${GOLDEN_DIR}/${GOLDEN_BASENAMES[$i]}" ]]; then
    echo "qwen4-35b-a3b-measure-and-score.sh: live golden not found at ${GOLDEN_DIR}/${GOLDEN_BASENAMES[$i]}" >&2
    exit 1
  fi
  GOLDEN_ARGS+=(--golden "${GOLDEN_DIR}/${GOLDEN_BASENAMES[$i]}")
done
for sha in "${GOLDEN_SHA256S[@]}"; do
  GOLDEN_PIN_ARGS+=(--golden-sha256 "${sha}")
done
for bytes in "${GOLDEN_BYTES_LIST[@]}"; do
  GOLDEN_PIN_ARGS+=(--golden-bytes "${bytes}")
done

WARMUP_ARGS=()
if [[ -n "${WARMUP_GOLDEN_BASE}" ]]; then
  if [[ ! -f "${GOLDEN_DIR}/${WARMUP_GOLDEN_BASE}" ]]; then
    echo "qwen4-35b-a3b-measure-and-score.sh: warmup golden not found at ${GOLDEN_DIR}/${WARMUP_GOLDEN_BASE}" >&2
    exit 1
  fi
  WARMUP_ARGS=(
    --warmup-golden "${GOLDEN_DIR}/${WARMUP_GOLDEN_BASE}"
    --warmup-golden-sha256 "${WARMUP_GOLDEN_SHA}"
    --warmup-golden-bytes "${WARMUP_GOLDEN_BYTES}"
  )
fi

CORRECTNESS_ARGS=()
HIDDEN_SHA="$(jq -r '.hidden_correctness_golden.sha256 // empty' "${CONTRACT}")"
HIDDEN_BYTES="$(jq -r '.hidden_correctness_golden.bytes // empty' "${CONTRACT}")"
if [[ -n "${HIDDEN_SHA}" ]]; then
  if ! printf '%s' "${HIDDEN_SHA}" | grep -Eq '^[0-9a-f]{64}$' \
    || ! printf '%s' "${HIDDEN_BYTES}" | grep -Eq '^[1-9][0-9]*$'; then
    echo "qwen4-35b-a3b-measure-and-score.sh: hidden_correctness_golden in ${CONTRACT} is malformed (sha256='${HIDDEN_SHA}', bytes='${HIDDEN_BYTES}')." >&2
    exit 1
  fi
  CORRECTNESS_GOLDEN_PATH="${MLXFAST_CORRECTNESS_GOLDEN_PATH:-}"
  if [[ -n "${CORRECTNESS_GOLDEN_PATH}" ]]; then
    if [[ ! -f "${CORRECTNESS_GOLDEN_PATH}" ]]; then
      echo "qwen4-35b-a3b-measure-and-score.sh: MLXFAST_CORRECTNESS_GOLDEN_PATH not found: ${CORRECTNESS_GOLDEN_PATH}" >&2
      exit 1
    fi
  else
    for candidate_json in "${GOLDEN_DIR}"/*.json; do
      [[ -f "${candidate_json}" ]] || continue
      cand_bytes="$(wc -c < "${candidate_json}" | tr -d '[:space:]')"
      [[ "${cand_bytes}" == "${HIDDEN_BYTES}" ]] || continue
      cand_sha="$(shasum -a 256 "${candidate_json}" | awk '{print $1}')"
      if [[ "${cand_sha}" == "${HIDDEN_SHA}" ]]; then
        CORRECTNESS_GOLDEN_PATH="${candidate_json}"
        break
      fi
    done
  fi
  if [[ -z "${CORRECTNESS_GOLDEN_PATH}" ]]; then
    echo "qwen4-35b-a3b-measure-and-score.sh: no staged file in ${GOLDEN_DIR} matches hidden_correctness_golden (sha256=${HIDDEN_SHA}, bytes=${HIDDEN_BYTES})." >&2
    exit 1
  fi
  CORRECTNESS_ARGS=(--correctness-golden "${CORRECTNESS_GOLDEN_PATH}")
  echo "qwen4-35b-a3b-measure-and-score.sh: hidden correctness oracle is ${CORRECTNESS_GOLDEN_PATH} (sha256 ${HIDDEN_SHA}, ${HIDDEN_BYTES} bytes)" >&2
fi

BASELINE_WORKSPACE="${MLXFAST_BASELINE_WORKSPACE:-}"
BASELINE_CALIBRATION="${MLXFAST_BASELINE_CALIBRATION:-}"
if [[ -z "${BASELINE_WORKSPACE}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: MLXFAST_BASELINE_WORKSPACE is unset." >&2
  exit 1
fi
if [[ ! -d "${BASELINE_WORKSPACE}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: MLXFAST_BASELINE_WORKSPACE is not a directory: ${BASELINE_WORKSPACE}" >&2
  exit 1
fi
if [[ -z "${BASELINE_CALIBRATION}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: MLXFAST_BASELINE_CALIBRATION is unset." >&2
  exit 1
fi
if [[ ! -f "${BASELINE_CALIBRATION}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: MLXFAST_BASELINE_CALIBRATION is not a file: ${BASELINE_CALIBRATION}" >&2
  exit 1
fi

ENGINE_BIN="${MLXFAST_ENGINE_BIN:-${SCRIPT_DIR}/.build/release/bench-worker}"
if [[ ! -x "${ENGINE_BIN}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: engine binary missing or not executable: ${ENGINE_BIN}" >&2
  exit 1
fi

ENGINE_BIN_ABS="$(cd "$(dirname "${ENGINE_BIN}")" && pwd -P)/$(basename "${ENGINE_BIN}")"
SCRIPT_DIR_ABS="$(cd "${SCRIPT_DIR}" && pwd -P)"
case "${ENGINE_BIN_ABS}" in
  "${SCRIPT_DIR_ABS}"/*)
    ENGINE_BIN_REL="${ENGINE_BIN_ABS#"${SCRIPT_DIR_ABS}"/}"
    ;;
  *)
    echo "qwen4-35b-a3b-measure-and-score.sh: the engine at ${ENGINE_BIN_ABS} is outside this checkout (${SCRIPT_DIR_ABS})." >&2
    exit 1
    ;;
esac

WEIGHTS_PATH="${MLXFAST_WEIGHTS_PATH:-${SCRIPT_DIR}/weights}"
if [[ ! -d "${WEIGHTS_PATH}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: the transformed weights directory is missing: ${WEIGHTS_PATH}" >&2
  exit 1
fi

WEIGHTS_PATH_ABS="$(cd "${WEIGHTS_PATH}" && pwd -P)"
case "${WEIGHTS_PATH_ABS}" in
  "${SCRIPT_DIR_ABS}"/*)
    :
    ;;
  *)
    echo "qwen4-35b-a3b-measure-and-score.sh: the transformed weights at ${WEIGHTS_PATH_ABS} are outside this checkout (${SCRIPT_DIR_ABS})." >&2
    exit 1
    ;;
esac

SCORE_PATH="${MLXFAST_SCORE_PATH:-score.json}"

if [[ "${MLXFAST_SKIP_HYGIENE:-0}" != "1" ]]; then
  "${SCRIPT_DIR}/tools/ranked-box-hygiene.sh"
fi

if [[ -n "${BENCH_WORKER_RESIDENT_SOCKET:-}" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: BENCH_WORKER_RESIDENT_SOCKET is set (${BENCH_WORKER_RESIDENT_SOCKET}); unset it." >&2
  exit 1
fi

if [[ "${MLXFAST_GPU_WINDOW_HELD:-0}" != "1" ]]; then
  if ! command -v python3 >/dev/null 2>&1; then
    echo "qwen4-35b-a3b-measure-and-score.sh: python3 is required to hold the GPU lock for the measurement window." >&2
    exit 1
  fi
  GPU_LOCK_PATH="${RESIDENT_UP_LOCK_PATH:-/tmp/mtplx-gpu-exclusive.lock}"
  GPU_LOCK_TIMEOUT_S="${MLXFAST_GPU_LOCK_TIMEOUT_S:-1800}"
  if ! printf '%s' "${GPU_LOCK_TIMEOUT_S}" | grep -Eq '^[1-9][0-9]*$'; then
    echo "qwen4-35b-a3b-measure-and-score.sh: MLXFAST_GPU_LOCK_TIMEOUT_S must be a positive integer (got '${GPU_LOCK_TIMEOUT_S}')." >&2
    exit 1
  fi
  export RESIDENT_UP_LOCK_PATH="${GPU_LOCK_PATH}"
  export MLXFAST_GPU_WINDOW_HELD=1
  echo "qwen4-35b-a3b-measure-and-score.sh: taking the GPU lock ${GPU_LOCK_PATH} for the whole measurement. benchd boots ONE resident per leg inside it." >&2
  exec python3 -c "
import fcntl, os, signal, sys
lock_path = sys.argv[1]
timeout_s = int(sys.argv[2])
argv = sys.argv[3:]
fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
os.set_inheritable(fd, True)
def on_timeout(*_):
    sys.stderr.write(
        \"qwen4-35b-a3b-measure-and-score.sh: another owner has held \"
        + lock_path
        + \" for \" + str(timeout_s) + \"s; refusing to measure beside another GPU owner. Nothing has been loaded.\\n\")
    sys.exit(1)
signal.signal(signal.SIGALRM, on_timeout)
signal.alarm(timeout_s)
fcntl.flock(fd, fcntl.LOCK_EX)
signal.alarm(0)
os.execv(argv[0], argv)
" "${GPU_LOCK_PATH}" "${GPU_LOCK_TIMEOUT_S}" \
    "${SCRIPT_DIR}/tools/qwen4-35b-a3b-measure-and-score.sh" "$@"
fi

DECLARED_DEPTH="$("${SCRIPT_DIR}/tools/spec-declaration.sh" draft-len)"
SPEC_ARGS=()
if [[ "${DECLARED_DEPTH}" != "0" ]]; then
  if "${BENCHD}" iterate --help 2>&1 | grep -q -- '--mtp-depth'; then
    SPEC_ARGS=(--mtp-depth "${DECLARED_DEPTH}")
    echo "qwen4-35b-a3b-measure-and-score.sh: the declaration requests MTP depth ${DECLARED_DEPTH}; benchd sends it on the wire and the engine's effective_spec echo is sealed." >&2
  else
    echo "qwen4-35b-a3b-measure-and-score.sh: REFUSING -- the declaration requests MTP depth ${DECLARED_DEPTH} but this benchd has no --mtp-depth." >&2
    exit 1
  fi
else
  echo "qwen4-35b-a3b-measure-and-score.sh: the declaration is serial; benchd sends no spec (depth 0)." >&2
fi

if [[ -z "${RESIDENT_UP_LOG_ROOT:-}" ]]; then
  RESIDENT_UP_LOG_ROOT="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/mlxfast-resident-logs"
  export RESIDENT_UP_LOG_ROOT
fi
if [[ -z "${RESIDENT_UP_LOG_DIR:-}" ]]; then
  RESIDENT_UP_LOG_DIR="$("${SCRIPT_DIR}/tools/resident-log-root.sh" prepare "${RESIDENT_UP_LOG_ROOT}")"
  export RESIDENT_UP_LOG_DIR
fi

BOX_ARGS=()
if [[ -z "${RUNNER_NAME:-}" ]]; then
  CALIBRATION_BOX="$(jq -r '.box // empty' "${BASELINE_CALIBRATION}" 2>/dev/null || true)"
  if [[ -n "${CALIBRATION_BOX}" ]]; then
    BOX_ARGS=(--box "${CALIBRATION_BOX}")
  fi
fi

CONTROL_ARGS=()
if "${BENCHD}" iterate --help 2>&1 | grep -q -- '--control-golden'; then
  CONTROL_PIN_ARGS=()
  for i in "${!SERIAL_GOLDEN_BASENAMES[@]}"; do
    control_path="${GOLDEN_DIR}/${SERIAL_GOLDEN_BASENAMES[$i]}"
    if [[ ! -f "${control_path}" ]]; then
      echo "qwen4-35b-a3b-measure-and-score.sh: serial golden not found at ${control_path}; the serial-control leg has no tape to verify against." >&2
      exit 1
    fi
    CONTROL_ARGS+=(--control-golden "${control_path}")
    echo "qwen4-35b-a3b-measure-and-score.sh: serial-control leg verifies against ${SERIAL_GOLDEN_BASENAMES[$i]} (sha256 ${SERIAL_GOLDEN_SHA256S[$i]}, ${SERIAL_GOLDEN_BYTES_LIST[$i]} bytes)" >&2
  done
  for sha in "${SERIAL_GOLDEN_SHA256S[@]}"; do
    CONTROL_PIN_ARGS+=(--control-golden-sha256 "${sha}")
  done
  for bytes in "${SERIAL_GOLDEN_BYTES_LIST[@]}"; do
    CONTROL_PIN_ARGS+=(--control-golden-bytes "${bytes}")
  done
  CONTROL_ARGS+=("${CONTROL_PIN_ARGS[@]}")
elif [[ "${SPEC_DESC}" != "serial" ]]; then
  echo "qwen4-35b-a3b-measure-and-score.sh: REFUSING -- the declaration is ${SPEC_DESC} but this benchd has no --control-golden." >&2
  exit 1
fi

exec "${BENCHD}" iterate \
  --engine "${ENGINE_BIN_REL}" \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  --weights "${WEIGHTS_PATH}" \
  "${GOLDEN_ARGS[@]}" \
  ${WARMUP_ARGS[@]+"${WARMUP_ARGS[@]}"} \
  ${CORRECTNESS_ARGS[@]+"${CORRECTNESS_ARGS[@]}"} \
  --mode official \
  --baseline-workspace "${BASELINE_WORKSPACE}" \
  --baseline-calibration "${BASELINE_CALIBRATION}" \
  ${CONTROL_ARGS[@]+"${CONTROL_ARGS[@]}"} \
  ${BOX_ARGS[@]+"${BOX_ARGS[@]}"} \
  --score-path "${SCORE_PATH}" \
  "${GOLDEN_PIN_ARGS[@]}" \
  --contract "${CONTRACT}"
