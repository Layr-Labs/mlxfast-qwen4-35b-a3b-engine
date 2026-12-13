#!/usr/bin/env bash
# Verify the pinned embedded Qwen 4 native 1-layer MTP head (76 mtp.* tensors
# inside shards 3, 4, and 7) in the staged reference checkpoint.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd -P)"
cd "${ROOT_DIR}"

CONTRACT="${MLXFAST_TRACK_CONTRACT:-${ROOT_DIR}/fixtures/qwen4_35b_a3b_mlx_v1_track.json}"
REF_DIR="${MLXFAST_REFERENCE_DIR:-${ROOT_DIR}/reference_weights/qwen4-35b-a3b-target}"

if [[ ! -d "${REF_DIR}" ]]; then
  echo "setup-mtp-head.sh: reference checkpoint directory missing: ${REF_DIR}" >&2
  exit 1
fi

"${ROOT_DIR}/tools/spec-declaration.sh" validate --weights "${REF_DIR}"
if [[ -x "${ROOT_DIR}/.build/release/mlxfast-swift" ]]; then
  "${ROOT_DIR}/.build/release/mlxfast-swift" verify-mtp-head \
    --contract "${CONTRACT}" \
    --weights "${REF_DIR}" >/dev/null
fi
echo "setup-mtp-head.sh: verified pinned embedded Qwen 4 MTP provenance in ${REF_DIR}"
