#!/usr/bin/env bash
# Overlay only benchmark.json editablePaths from an untrusted submission
# checkout onto the trusted checkout (the current working directory) for track
# qwen4-35b-a3b-mlx-v1.
set -euo pipefail

: "${SUBMISSION_WORKTREE:?SUBMISSION_WORKTREE is required}"

CONTRACT_PATH="${CONTRACT_PATH:-benchmark.json}"

# Pinned measurement harness exclusion: benchd is what MEASURES a submission.
# Kept in lockstep with enforce-modifiable-surface.sh FORBIDDEN_SURFACE_PATHS
# and lint-benchmark-manifest.py FORBIDDEN_EDITABLE.
FORBIDDEN_OVERLAY_PATHS=("benchd" ".gitmodules" "benchd.pin" "benchd-bin")

# Case-folding and filesystem-identity checks protect case-insensitive APFS
# ranked boxes against alternate-case or Unicode-folded spellings.
fold_case() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }

path_identity() {
  local path="$1"
  [[ -e "${path}" ]] || return 1
  stat -f '%d:%i' "${path}" 2>/dev/null || stat -c '%d:%i' "${path}" 2>/dev/null
}

reaches_forbidden_path() {
  local path="$1" forbidden folded_path folded_forbidden forbidden_identity prefix identity
  folded_path="$(fold_case "${path}")"
  for forbidden in "${FORBIDDEN_OVERLAY_PATHS[@]}"; do
    folded_forbidden="$(fold_case "${forbidden}")"
    if [[ "${folded_path}" == "${folded_forbidden}" \
       || "${folded_path}" == "${folded_forbidden}/"* \
       || "${folded_forbidden}" == "${folded_path}/"* ]]; then
      return 0
    fi
    forbidden_identity="$(path_identity "${forbidden}")" || continue
    prefix="${path}"
    while [[ -n "${prefix}" && "${prefix}" != "." && "${prefix}" != "/" ]]; do
      if identity="$(path_identity "${prefix}")" && [[ "${identity}" == "${forbidden_identity}" ]]; then
        return 0
      fi
      prefix="$(dirname -- "${prefix}")"
    done
  done
  return 1
}

if [[ ! -d "${SUBMISSION_WORKTREE}" ]]; then
  echo "::error::submission worktree not found at ${SUBMISSION_WORKTREE}" >&2
  exit 1
fi
if [[ ! -f "${CONTRACT_PATH}" ]]; then
  echo "::error::trusted benchmark contract missing at ${CONTRACT_PATH}" >&2
  exit 1
fi
if ! command -v jq >/dev/null 2>&1; then
  echo "::error::jq is required to read editablePaths from ${CONTRACT_PATH}" >&2
  exit 1
fi

validate_contract_path() {
  local path="$1"
  if [[ -z "${path}" || "${path}" == /* || "${path}" == :* || "${path}" == *\\* ]]; then
    echo "::error::invalid editable path '${path}' in ${CONTRACT_PATH}" >&2
    exit 1
  fi
  case "/${path}/" in
    *"/../"*|*"/./"*)
      echo "::error::invalid editable path '${path}' in ${CONTRACT_PATH}" >&2
      exit 1
      ;;
  esac
  if reaches_forbidden_path "${path}"; then
    echo "::error::editable path '${path}' in ${CONTRACT_PATH} covers the measurement-harness surface (benchd-bin, or the retired benchd.pin spelling) or a retired submodule spelling; refusing to overlay it" >&2
    exit 1
  fi
}

OPTIONAL_EDITABLE_PATHS=()
while IFS= read -r optional_path; do
  [[ -n "${optional_path}" ]] && OPTIONAL_EDITABLE_PATHS+=("${optional_path}")
done < <(jq -r '(.optionalEditablePaths // [])[]' "${CONTRACT_PATH}")

is_optional_editable_path() {
  local candidate="$1" optional
  for optional in ${OPTIONAL_EDITABLE_PATHS[@]+"${OPTIONAL_EDITABLE_PATHS[@]}"}; do
    [[ "${candidate}" == "${optional}" ]] && return 0
  done
  return 1
}

validate_overlay_tree() {
  local path="$1"
  if find "${path}" -type l -print -quit | grep -q .; then
    echo "::error file=${path}::overlaid editable paths must not contain symlinks" >&2
    exit 1
  fi
  if find "${path}" ! -type f ! -type d -print -quit | grep -q .; then
    echo "::error file=${path}::overlaid editable paths must contain only regular files and directories" >&2
    exit 1
  fi
  if find "${path}" -type f -links +1 -print -quit | grep -q .; then
    echo "::error file=${path}::overlaid editable paths must not contain hardlinked files" >&2
    exit 1
  fi
  if find "${path}" \( -perm -4000 -o -perm -2000 \) -print -quit | grep -q .; then
    echo "::error file=${path}::overlaid editable paths must not contain setuid or setgid files" >&2
    exit 1
  fi
}

### Stale-editable-file detection (report-only) ###############################
TRUSTED_MAIN_SHA="${TRUSTED_MAIN_SHA:-}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd -P)"
HARDENED_GIT="${SCRIPT_DIR}/hardened-git.sh"

submission_git() {
  if [[ -x "${HARDENED_GIT}" ]]; then
    "${HARDENED_GIT}" -C "${SUBMISSION_WORKTREE}" "$@"
  else
    git -C "${SUBMISSION_WORKTREE}" "$@"
  fi
}

path_is_editable() {
  local candidate="$1" allowed
  while IFS= read -r allowed; do
    [[ -n "${allowed}" ]] || continue
    if [[ "${candidate}" == "${allowed}" || "${candidate}" == "${allowed}/"* ]]; then
      return 0
    fi
  done < <(jq -r '.editablePaths[]' "${CONTRACT_PATH}")
  return 1
}

report_stale_editable_overlays() {
  [[ -n "${TRUSTED_MAIN_SHA}" ]] || return 0
  local merge_base stale=0 path
  merge_base="$(submission_git merge-base HEAD "${TRUSTED_MAIN_SHA}" 2>/dev/null || true)"
  if [[ -z "${merge_base}" ]]; then
    echo "::warning::could not resolve a merge base between the submission and trusted main ${TRUSTED_MAIN_SHA}; skipping the stale-editable-file check" >&2
    return 0
  fi
  [[ "${merge_base}" != "${TRUSTED_MAIN_SHA}" ]] || return 0

  while IFS= read -r path; do
    [[ -n "${path}" ]] || continue
    path_is_editable "${path}" || continue
    if submission_git diff --no-renames --quiet "${merge_base}" HEAD -- "${path}" 2>/dev/null; then
      echo "::warning file=${path}::${path} changed on trusted main after this submission branched, and the submission still carries the pre-change content; the overlay will use the OLDER file (and promoting this submission would revert the change on main)" >&2
      stale=$((stale + 1))
    fi
  done < <(submission_git diff --no-renames --name-only "${merge_base}" "${TRUSTED_MAIN_SHA}" 2>/dev/null || true)

  if [[ "${stale}" -gt 0 ]]; then
    echo "::warning::${stale} editable file(s) are overlaid at their pre-branch content because trusted main moved after this submission branched; re-sync the submission with current main to pick the changes up" >&2
  fi
  echo "benchmark: stale-editable-file check complete (merge_base=${merge_base} stale=${stale})"
}

report_stale_editable_overlays

# Read the trusted allowlist up front and fail closed if malformed or empty.
if ! jq -e 'type == "object"' >/dev/null 2>&1 "${CONTRACT_PATH}"; then
  echo "::error::${CONTRACT_PATH} does not parse as a JSON object; refusing to report a successful overlay that moved nothing" >&2
  exit 1
fi
EDITABLE_PATHS=()
while IFS= read -r editable_path; do
  [[ -n "${editable_path}" ]] && EDITABLE_PATHS+=("${editable_path}")
done < <(jq -r '.editablePaths[]' "${CONTRACT_PATH}")
if (( ${#EDITABLE_PATHS[@]} == 0 )); then
  echo "::error::${CONTRACT_PATH} lists no editablePaths; refusing to report a successful overlay that moved nothing" >&2
  exit 1
fi

for editable_path in "${EDITABLE_PATHS[@]}"; do
  validate_contract_path "${editable_path}"

  source_path="${SUBMISSION_WORKTREE}/${editable_path}"
  target_path="${editable_path}"

  if [[ ! -e "${source_path}" ]]; then
    if is_optional_editable_path "${editable_path}"; then
      echo "benchmark: optional editable path ${editable_path} absent from the submission; keeping the trusted copy (the contract default)"
      continue
    fi
    echo "::error file=${editable_path}::submitted editable path is missing" >&2
    exit 1
  fi
  if find "${source_path}" -type l -print -quit | grep -q .; then
    echo "::error file=${editable_path}::submitted editable paths must not contain symlinks" >&2
    exit 1
  fi

  rm -rf "${target_path}"
  mkdir -p "$(dirname "${target_path}")"
  if [[ -d "${source_path}" ]]; then
    mkdir -p "${target_path}"
    (cd "${source_path}" && tar -cf - .) | (cd "${target_path}" && tar -xf -)
  else
    cp "${source_path}" "${target_path}"
  fi
  validate_overlay_tree "${target_path}"

  echo "benchmark: overlaid editable path ${editable_path}"
done

echo "benchmark: trusted harness retained; submitted editable paths overlaid"
