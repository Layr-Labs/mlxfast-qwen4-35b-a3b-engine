#!/usr/bin/env bash
# Deterministic, offline half of the submission static review for track
# qwen4-35b-a3b-mlx-v1: mechanical byte caps and editable-surface path rules
# enforced before any submitted code is built or dispatched.
#
# Usage (exactly one mode must be selected, explicitly):
#   CONTRACT_PATH=benchmark.json \
#   MLXFAST_SUBMISSION_REVIEW_BASE_SHA=<sha> [HEAD_SHA=<sha>] \
#   [MLXFAST_SUBMISSION_STATIC_REVIEW_OUT_DIR=<dir>] \
#   .github/scripts/submission-static-review-checks.sh
#
#   CONTRACT_PATH=benchmark.json \
#   MLXFAST_SUBMISSION_REVIEW_MODE=whole-surface \
#   [MLXFAST_SUBMISSION_STATIC_REVIEW_OUT_DIR=<dir>] \
#   .github/scripts/submission-static-review-checks.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd -P)"
HARDENED_GIT="${SCRIPT_DIR}/hardened-git.sh"

CONTRACT_PATH="${CONTRACT_PATH:-benchmark.json}"

if ! command -v jq >/dev/null 2>&1; then
  echo "::error::jq is required to read ${CONTRACT_PATH}" >&2
  exit 1
fi
if [[ ! -s "${CONTRACT_PATH}" ]]; then
  echo "::error file=${CONTRACT_PATH}::benchmark contract is missing or empty" >&2
  exit 1
fi

### Mode selection (explicit opt-in for whole-surface mode) ###################
review_base="${MLXFAST_SUBMISSION_REVIEW_BASE_SHA:-}"
review_head="${HEAD_SHA:-HEAD}"
review_mode="${MLXFAST_SUBMISSION_REVIEW_MODE:-}"

if [[ -n "${MLXFAST_SUBMISSION_REVIEW_BASE_SHA+set}" && -z "${MLXFAST_SUBMISSION_REVIEW_BASE_SHA}" ]]; then
  echo "::error::MLXFAST_SUBMISSION_REVIEW_BASE_SHA is set but empty (did git merge-base fail?); refusing to fall back to whole-surface review" >&2
  exit 1
fi

if [[ -n "${review_base}" ]]; then
  if [[ -n "${review_mode}" && "${review_mode}" != "diff" ]]; then
    echo "::error::MLXFAST_SUBMISSION_REVIEW_MODE='${review_mode}' contradicts MLXFAST_SUBMISSION_REVIEW_BASE_SHA (a base sha selects diff mode); refusing an ambiguous review request" >&2
    exit 1
  fi
elif [[ "${review_mode}" != "whole-surface" ]]; then
  echo "::error::no review mode selected: set MLXFAST_SUBMISSION_REVIEW_BASE_SHA for diff mode, or MLXFAST_SUBMISSION_REVIEW_MODE=whole-surface to review the work-tree contract and the whole editable surface (only valid in the TRUSTED checkout, after the overlay). Got MLXFAST_SUBMISSION_REVIEW_MODE='${review_mode}'" >&2
  exit 1
fi

if [[ -n "${review_base}" ]]; then
  if ! command -v git >/dev/null 2>&1 || ! "${HARDENED_GIT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "::error::MLXFAST_SUBMISSION_REVIEW_BASE_SHA is set but this is not a git work tree" >&2
    exit 1
  fi
  if ! review_base="$("${HARDENED_GIT}" rev-parse --verify --quiet "${review_base}^{commit}")"; then
    echo "::error::submission review base '${MLXFAST_SUBMISSION_REVIEW_BASE_SHA}' is not a resolvable commit" >&2
    exit 1
  fi
  if ! review_head="$("${HARDENED_GIT}" rev-parse --verify --quiet "${review_head}^{commit}")"; then
    echo "::error::submission review head '${HEAD_SHA:-HEAD}' is not a resolvable commit" >&2
    exit 1
  fi
  if [[ "$("${HARDENED_GIT}" rev-parse HEAD)" != "${review_head}" ]]; then
    echo "::error::review head ${review_head} is not the checked-out HEAD; work-tree content would not match the reviewed diff" >&2
    exit 1
  fi
  if ! contract_source="$("${HARDENED_GIT}" show "${review_base}:${CONTRACT_PATH}")"; then
    echo "::error::cannot read ${CONTRACT_PATH} from review base ${review_base}" >&2
    exit 1
  fi
  contract_origin="${CONTRACT_PATH} at review base ${review_base}"
else
  contract_source="$(cat "${CONTRACT_PATH}")"
  contract_origin="${CONTRACT_PATH}"
fi

if ! jq -e 'type == "object"' >/dev/null 2>&1 <<<"${contract_source}"; then
  echo "::error::${contract_origin} does not parse as a JSON object" >&2
  exit 1
fi

### Byte caps (manifest > compiled-in fallback, matching Swift enforcer) ######
budget_kind="$(jq -r \
  'if has("editableSurfaceByteBudget") then (.editableSurfaceByteBudget | type) else "absent" end' \
  <<<"${contract_source}")"
if [[ "${budget_kind}" != "absent" && "${budget_kind}" != "object" ]]; then
  echo "::error::editableSurfaceByteBudget in ${contract_origin} is a ${budget_kind}, not an object; refusing to review under a malformed budget" >&2
  exit 1
fi

resolve_cap() { # resolve_cap VAR_NAME CONTRACT_KEY FALLBACK
  local var="$1" key="$2" fallback="$3" kind value
  if [[ "${budget_kind}" != "object" ]]; then
    printf -v "${var}" '%s' "${fallback}"
    return 0
  fi
  kind="$(jq -r --arg k "${key}" \
    'if (.editableSurfaceByteBudget | has($k)) then (.editableSurfaceByteBudget[$k] | type) else "absent" end' \
    <<<"${contract_source}")"
  case "${kind}" in
    absent)
      printf -v "${var}" '%s' "${fallback}"
      ;;
    number)
      value="$(jq -r --arg k "${key}" '.editableSurfaceByteBudget[$k] | . + 0 | tostring' <<<"${contract_source}")"
      printf -v "${var}" '%s' "${value}"
      ;;
    *)
      echo "::error::editableSurfaceByteBudget.${key} in ${contract_origin} is a ${kind}, not a positive integer; refusing a malformed cap instead of substituting one" >&2
      exit 1
      ;;
  esac
}

# Fallbacks must equal benchmark.json's declared caps (checked by
# tools/lint-benchmark-manifest.py and tools/test-submission-security.sh).
resolve_cap MAX_BYTES maxTotalBytes 15000000
resolve_cap MAX_FILE_BYTES maxFileBytes 524288
resolve_cap MAX_GROWTH_BYTES maxGrowthBytes 262144

for cap_name in MAX_BYTES MAX_FILE_BYTES MAX_GROWTH_BYTES; do
  if ! [[ "${!cap_name}" =~ ^[1-9][0-9]*$ ]]; then
    echo "::error::${cap_name} must be a positive integer, got '${!cap_name}'" >&2
    exit 1
  fi
done
if (( MAX_FILE_BYTES > MAX_BYTES )); then
  echo "::error::maxFileBytes (${MAX_FILE_BYTES}) exceeds maxTotalBytes (${MAX_BYTES}); the per-file cap can never bind" >&2
  exit 1
fi

### Track selection ###########################################################
if [[ -n "${MLXFAST_SUBMISSION_TRACK_ID+set}" && -z "${MLXFAST_SUBMISSION_TRACK_ID}" ]]; then
  echo "::error::MLXFAST_SUBMISSION_TRACK_ID is set but empty (did the workflow track env fail to resolve?); refusing to fall back to a default review policy" >&2
  exit 1
fi
CONTRACT_TRACK_ID="$(jq -r '.staticReviewTrackId // empty' <<<"${contract_source}")"
if [[ -z "${CONTRACT_TRACK_ID}" ]]; then
  echo "::error::staticReviewTrackId is missing from ${contract_origin}; refusing to review under an unnamed policy" >&2
  exit 1
fi
TRACK_ID="${MLXFAST_SUBMISSION_TRACK_ID:-${CONTRACT_TRACK_ID}}"
if [[ "${TRACK_ID}" != "${CONTRACT_TRACK_ID}" ]]; then
  echo "::error::submission static-review track '${TRACK_ID}' is not the track this contract declares ('${CONTRACT_TRACK_ID}')" >&2
  exit 1
fi

OUT_DIR="${MLXFAST_SUBMISSION_STATIC_REVIEW_OUT_DIR:-}"
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/submission-review.XXXXXX")"
  trap 'rm -rf "${OUT_DIR}"' EXIT
else
  mkdir -p "${OUT_DIR}"
fi
files_ndjson="${OUT_DIR}/files.ndjson"
: > "${files_ndjson}"
submission_diff_path="${OUT_DIR}/submission.diff"
: > "${submission_diff_path}"

validate_contract_path() {
  local path="$1"
  if [[ -z "${path}" || "${path}" == /* || "${path}" == :* || "${path}" == *\\* ]]; then
    echo "::error::invalid editable path '${path}' in ${contract_origin}" >&2
    exit 1
  fi
  case "/${path}/" in
    *"/../"*|*"/./"*)
      echo "::error::invalid editable path '${path}' in ${contract_origin}" >&2
      exit 1
      ;;
  esac
}

exempt_paths=()
is_exempt_path() {
  local candidate="$1" exempt
  for exempt in ${exempt_paths[@]+"${exempt_paths[@]}"}; do
    if [[ "${candidate}" == "${exempt}" || "${candidate}" == "${exempt}/"* ]]; then
      return 0
    fi
  done
  return 1
}

total_bytes=0
file_count=0
deleted_path_count=0
stale_clone_hint=""

check_disallowed_editable_file() {
  local file_path="$1"
  local base_name lower_name norm_path
  norm_path="${file_path#./}"
  base_name="$(basename -- "${norm_path}")"
  lower_name="$(printf '%s' "${base_name}" | tr '[:upper:]' '[:lower:]')"
  # Refuse git attribute/hook/submodule metadata smuggling inside editablePaths.
  if [[ "${lower_name}" == ".gitattributes" || "${lower_name}" == ".gitconfig" || "${lower_name}" == ".gitmodules" ]]; then
    echo "::error file=${norm_path}::git metadata file '${base_name}' is forbidden inside editablePaths" >&2
    exit 1
  fi
  # CMake guard: CMake executes arbitrary build-time commands during
  # build-mlx-metallib.sh. Refuse any CMake file modified/added in diff mode,
  # any CMake file outside the single upstream MLX kernels/CMakeLists.txt in
  # whole-surface mode, and any dangerous CMake directives anywhere.
  if [[ "${lower_name}" == "cmakelists.txt" || "${lower_name}" == *.cmake ]]; then
    if [[ -n "${review_base}" ]]; then
      echo "::error file=${norm_path}::CMake file '${norm_path}' cannot be added or modified inside editablePaths" >&2
      exit 1
    fi
    if [[ "${norm_path}" != "Vendor/mlx-swift/Source/Cmlx/mlx/mlx/backend/metal/kernels/CMakeLists.txt" ]]; then
      echo "::error file=${norm_path}::unexpected CMake file '${norm_path}' is forbidden inside editablePaths" >&2
      exit 1
    fi
    if grep -Eiq '(^|[^[:alnum:]_])(execute_process|file[[:space:]]*\(|find_program|fetchcontent|externalproject|try_compile|try_run|configure_file|load_command)' "${file_path}"; then
      echo "::error file=${norm_path}::forbidden CMake directive detected in '${norm_path}'" >&2
      exit 1
    fi
  fi
  # Refuse disallowed binary/archive extensions inside editablePaths.
  # NUL-byte content scanning runs in one batched python3 pass over collected
  # files below to avoid per-file subshell overhead.
  case "${lower_name}" in
    *.bin|*.safetensors|*.metallib|*.dylib|*.a|*.o|*.so|*.zip|*.tar|*.gz|*.bz2|*.xz|*.7z|*.png|*.jpg|*.jpeg|*.gif|*.webp|*.pdf|*.wasm|*.pyc|*.gguf|*.pt|*.pth|*.onnx)
      echo "::error file=${norm_path}::binary or archive file '${base_name}' is forbidden inside editablePaths" >&2
      exit 1
      ;;
  esac
}

collected_paths_file="${OUT_DIR}/collected-paths.z"
: > "${collected_paths_file}"

collect_file() {
  local file_path="$1"
  [[ -f "${file_path}" ]] || return 0
  check_disallowed_editable_file "${file_path}"
  printf '%s\0' "${file_path}" >> "${collected_paths_file}"
  local bytes
  bytes="$(wc -c < "${file_path}" | tr -d ' ')"
  if ! [[ "${bytes}" =~ ^[0-9]+$ ]]; then
    echo "::error file=${file_path}::could not determine file size" >&2
    exit 1
  fi
  if (( bytes > MAX_FILE_BYTES )); then
    echo "::error file=${file_path}::editable file is ${bytes} bytes, above the per-file static review limit ${MAX_FILE_BYTES}; refusing an oversized file that could hide lookup tables" >&2
    exit 1
  fi
  total_bytes=$((total_bytes + bytes))
  file_count=$((file_count + 1))
  if (( total_bytes > MAX_BYTES )); then
    echo "::error::editable submission source is ${total_bytes} bytes, above static review limit ${MAX_BYTES}; refusing oversized source that could hide lookup tables${stale_clone_hint}" >&2
    exit 1
  fi
  jq -n \
    --arg path "${file_path}" \
    --argjson bytes "${bytes}" \
    --rawfile content "${file_path}" \
    '{path: $path, bytes: $bytes, content: $content}' >> "${files_ndjson}"
}

editable_paths=()
while IFS= read -r editable_path; do
  editable_paths+=("${editable_path}")
done < <(jq -r '.editablePaths[]' <<<"${contract_source}")
while IFS= read -r exempt_path; do
  [[ -n "${exempt_path}" ]] && exempt_paths+=("${exempt_path}")
done < <(jq -r '(.editableSurfaceByteBudget.exemptPaths // [])[]' <<<"${contract_source}")

if (( ${#editable_paths[@]} == 0 )); then
  echo "::error::${contract_origin} lists no editablePaths for static review" >&2
  exit 1
fi

for exempt_path in ${exempt_paths[@]+"${exempt_paths[@]}"}; do
  validate_contract_path "${exempt_path}"
done

reviewed_paths=()
for editable_path in "${editable_paths[@]}"; do
  validate_contract_path "${editable_path}"
  if is_exempt_path "${editable_path}"; then
    echo "submission-review: editable path ${editable_path} is byte-budget exempt; excluded from the reviewed payload"
    continue
  fi
  reviewed_paths+=("${editable_path}")
done
if (( ${#reviewed_paths[@]} == 0 )); then
  echo "::error::${contract_origin} lists no reviewable editablePaths (every entry is byte-budget exempt)" >&2
  exit 1
fi

if [[ -n "${review_base}" ]]; then
  changed_paths_file="${OUT_DIR}/changed-paths.z"
  changed_present_paths_file="${OUT_DIR}/changed-present-paths.z"
  changed_path_count=0

  "${HARDENED_GIT}" diff --no-renames --name-only -z "${review_base}" "${review_head}" -- "${reviewed_paths[@]}" \
    > "${changed_paths_file}"
  "${HARDENED_GIT}" diff --no-renames --name-only -z --diff-filter=d "${review_base}" "${review_head}" -- "${reviewed_paths[@]}" \
    > "${changed_present_paths_file}"

  while IFS= read -r -d '' file_path; do
    changed_path_count=$((changed_path_count + 1))
  done < "${changed_paths_file}"

  deleted_paths_file="${OUT_DIR}/deleted-paths.z"
  "${HARDENED_GIT}" diff --no-renames --name-only -z --diff-filter=D "${review_base}" "${review_head}" -- "${reviewed_paths[@]}" \
    > "${deleted_paths_file}"
  first_deleted_path=""
  while IFS= read -r -d '' file_path; do
    deleted_path_count=$((deleted_path_count + 1))
    del_base="$(basename -- "${file_path}")"
    del_lower="$(printf '%s' "${del_base}" | tr '[:upper:]' '[:lower:]')"
    if [[ "${del_lower}" == "cmakelists.txt" || "${del_lower}" == *.cmake ]]; then
      echo "::error file=${file_path}::CMake file '${file_path}' cannot be deleted inside editablePaths" >&2
      exit 1
    fi
    if [[ -z "${first_deleted_path}" ]]; then
      first_deleted_path="${file_path}"
    fi
  done < "${deleted_paths_file}"
  if (( deleted_path_count > 0 )); then
    stale_clone_hint=". Note: this submission deletes ${deleted_path_count} editable file(s) that exist on the trusted base (first: ${first_deleted_path}); that usually means it was packaged from a stale clone that predates the current editablePaths surface, not deliberate deletion. Re-sync the clone with current main and resubmit"
    echo "submission-review: ${deleted_path_count} editable file(s) deleted versus base ${review_base} (first: ${first_deleted_path}); if unintentional, the submission likely came from a stale clone" >&2
  fi

  if (( changed_path_count == 0 )); then
    echo "submission-review: no editable files changed versus ${review_base}; nothing to review"
    exit 0
  fi

  base_surface_bytes=0
  head_surface_bytes=0
  while IFS= read -r -d '' changed_path; do
    if "${HARDENED_GIT}" cat-file -e "${review_base}:${changed_path}" 2>/dev/null; then
      base_surface_bytes=$((base_surface_bytes + $("${HARDENED_GIT}" cat-file -s "${review_base}:${changed_path}")))
    fi
    if "${HARDENED_GIT}" cat-file -e "${review_head}:${changed_path}" 2>/dev/null; then
      head_surface_bytes=$((head_surface_bytes + $("${HARDENED_GIT}" cat-file -s "${review_head}:${changed_path}")))
    fi
  done < "${changed_paths_file}"
  surface_growth_bytes=$((head_surface_bytes - base_surface_bytes))
  if (( surface_growth_bytes > MAX_GROWTH_BYTES )); then
    echo "::error::submission grows the editable surface by ${surface_growth_bytes} bytes (changed files: ${base_surface_bytes} -> ${head_surface_bytes}), above the growth limit ${MAX_GROWTH_BYTES}; refusing growth that could hide lookup tables" >&2
    exit 1
  fi
  echo "submission-review: editable surface growth ${surface_growth_bytes} bytes across ${changed_path_count} changed path(s) (limit ${MAX_GROWTH_BYTES})"

  while IFS= read -r -d '' file_path; do
    if [[ -h "${file_path}" || ! -f "${file_path}" ]]; then
      echo "::error file=${file_path}::changed editable path is missing or not a regular file in the checkout" >&2
      exit 1
    fi
    collect_file "${file_path}"
  done < "${changed_present_paths_file}"

  "${HARDENED_GIT}" diff --no-renames "${review_base}" "${review_head}" -- "${reviewed_paths[@]}" > "${submission_diff_path}"
  diff_bytes="$(wc -c < "${submission_diff_path}" | tr -d ' ')"
  if ! [[ "${diff_bytes}" =~ ^[0-9]+$ ]]; then
    echo "::error::could not determine submission diff size" >&2
    exit 1
  fi
  total_bytes=$((total_bytes + diff_bytes))
  if (( total_bytes > MAX_BYTES )); then
    echo "::error::editable submission source plus diff is ${total_bytes} bytes, above static review limit ${MAX_BYTES}; refusing oversized source that could hide lookup tables${stale_clone_hint}" >&2
    exit 1
  fi
else
  for editable_path in "${reviewed_paths[@]}"; do
    if [[ ! -e "${editable_path}" ]]; then
      echo "::error file=${editable_path}::editable path missing after overlay" >&2
      exit 1
    fi
    if find "${editable_path}" -type l -print -quit | grep -q .; then
      echo "::error file=${editable_path}::editable path is or contains a symlink; refusing a whole-surface review that would byte-count through a link" >&2
      exit 1
    fi
    if find "${editable_path}" ! -type f ! -type d -print -quit | grep -q .; then
      echo "::error file=${editable_path}::editable path contains a non-regular file; refusing a whole-surface review of a surface that is not plain files and directories" >&2
      exit 1
    fi
    while IFS= read -r -d '' file_path; do
      collect_file "${file_path}"
    done < <(find "${editable_path}" -type f -print0)
  done

  if (( file_count == 0 )); then
    echo "::error::editable paths selected no files for static review" >&2
    exit 1
  fi
fi

if [[ -s "${collected_paths_file}" ]]; then
  python3 - "${collected_paths_file}" <<'PY'
import sys

paths_file = sys.argv[1]
with open(paths_file, "rb") as handle:
    raw = handle.read()
for entry in raw.split(b"\0"):
    if not entry:
        continue
    path = entry.decode("utf-8", errors="surrogateescape")
    with open(path, "rb") as f:
        if b"\x00" in f.read():
            norm = path[2:] if path.startswith("./") else path
            sys.stderr.write(
                f"::error file={norm}::binary blob (contains NUL byte) is forbidden inside editablePaths\n"
            )
            sys.exit(1)
PY
fi

echo "submission-review: deterministic checks passed for track ${TRACK_ID} (files=${file_count} bytes=${total_bytes} limits total=${MAX_BYTES} file=${MAX_FILE_BYTES} growth=${MAX_GROWTH_BYTES})"
