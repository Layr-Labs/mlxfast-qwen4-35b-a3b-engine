#!/usr/bin/env bash
# Rejects diffs that touch files outside the benchmark contract's editablePaths.
# The allowlist is read from the BASE commit so a PR cannot grant itself access.
# Usage: BASE_SHA=<sha> HEAD_SHA=<sha> [CONTRACT_PATH=<contract>] enforce-modifiable-surface.sh
set -euo pipefail

: "${BASE_SHA:?BASE_SHA is required}"
: "${HEAD_SHA:?HEAD_SHA is required}"

CONTRACT_PATH="${CONTRACT_PATH:-benchmark.json}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd -P)"
HARDENED_GIT="${SCRIPT_DIR}/hardened-git.sh"

if ! command -v jq >/dev/null 2>&1; then
  echo "::error::jq is required to read editablePaths from ${CONTRACT_PATH}"
  exit 1
fi

# Read the contract from the BASE commit, never from the submission work tree.
if ! contract_source="$("${HARDENED_GIT}" show "${BASE_SHA}:${CONTRACT_PATH}")"; then
  echo "::error::cannot read ${CONTRACT_PATH} from base commit ${BASE_SHA}"
  exit 1
fi
if ! allowed="$(jq -r '.editablePaths[]' <<<"${contract_source}")" \
  || [[ -z "${allowed//[[:space:]]/}" ]]; then
  echo "::error::${CONTRACT_PATH} at base commit ${BASE_SHA} lists no usable editablePaths"
  exit 1
fi

# core.quotePath=false emits raw UTF-8 pathnames so device:inode checks cover
# non-ASCII APFS case-folded spellings. --no-renames ensures a rename from a
# trusted path into an editable path surfaces the deleted trusted source path
# rather than printing only the destination inside editablePaths.
changed="$("${HARDENED_GIT}" -c core.quotePath=false diff --no-renames --name-only "${BASE_SHA}" "${HEAD_SHA}")"

# Measurement-harness surface exclusion, kept in lockstep with
# overlay-editable-paths.sh and lint-benchmark-manifest.py.
FORBIDDEN_SURFACE_PATHS=("benchd" ".gitmodules" "benchd.pin" "benchd-bin")
fold_case() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }

path_identity() {
  local path="$1"
  [[ -e "${path}" ]] || return 1
  stat -f '%d:%i' "${path}" 2>/dev/null || stat -c '%d:%i' "${path}" 2>/dev/null
}

reaches_forbidden_path() {
  local path="$1" forbidden folded_path folded_forbidden forbidden_identity prefix identity
  folded_path="$(fold_case "${path}")"
  for forbidden in "${FORBIDDEN_SURFACE_PATHS[@]}"; do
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

bad=0
while IFS= read -r f; do
  [[ -z "${f}" ]] && continue
  if reaches_forbidden_path "${f}"; then
    echo "::error file=${f}::${f} reaches the measurement-harness surface (benchd-bin, or the retired benchd.pin spelling) or a retired submodule spelling; a submission must never be able to change what scores it"
    bad=1
    continue
  fi
  ok=0
  while IFS= read -r allowed_path; do
    [[ -z "${allowed_path}" ]] && continue
    if [[ "${f}" == "${allowed_path}" || "${f}" == "${allowed_path}/"* ]]; then
      ok=1
      break
    fi
  done <<<"${allowed}"
  if [[ "${ok}" == "0" ]]; then
    echo "::error file=${f}::${f} is outside the modifiable surface (see editablePaths in ${CONTRACT_PATH})"
    bad=1
  fi
done <<<"${changed}"
exit "${bad}"
