#!/usr/bin/env bash
# Stage the scored engine -- `bench-worker` -- alongside its sibling runtime
# artifacts (`mlx.metallib`, `mlx.metallib.fingerprint`, `pagedattention.metal`,
# and `mlx-swift-lm_MLXLMCommon.bundle` carrying `Qwen4Metal/*.metal`) into the
# fixed path benchd resolves (`.build/<config>/bench-worker`).
#
# WHY THIS EXISTS. benchd resolves the scored engine at a FIXED
# workspace-relative path -- <workspace>/.build/release/bench-worker -- and
# Metal loads mlx.metallib from the SAME directory as the running binary (Cmlx
# searches next to the executable). The worker is BUILT under its own SwiftPM
# scratch root (.build-worker) so a participant-code compile can never write
# into the trusted CLI's .build tree, and mlx.metallib is emitted next to that
# scratch binary (.build-worker/release/mlx.metallib).
#
# Additionally, Qwen 4 native Metal kernels require the three header preambles
# (`gemm.metal`, `quantized_utils.metal`, `quantized.metal`) inside the sibling
# `mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/` directory (validated at worker
# startup by `Qwen4ExpMetalHeaders.validateResources()`), and paged attention
# resolves `pagedattention.metal` beside the executable.
#
# Only this trusted step copies the finished set into `.build/<config>/`,
# preserving scratch-root build isolation. ALL inputs are validated before ANY
# file in `.build/<config>/` is created or replaced, so a refusal never leaves
# a mixed or partially staged directory.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." >/dev/null && pwd -P)"
cd "${ROOT_DIR}"

repository_path() {
  local candidate="$1"
  if [[ "${candidate}" == /* ]]; then
    printf '%s\n' "${candidate}"
  else
    printf '%s/%s\n' "${ROOT_DIR}" "${candidate#./}"
  fi
}

BUILD_CONFIGURATION="${MLXFAST_SWIFT_CONFIGURATION:-release}"

# SOURCE artifacts from the participant engine's scratch root.
BENCH_WORKER_BIN="$(repository_path \
  "${MLXFAST_BENCH_WORKER_EXECUTABLE:-.build-worker/${BUILD_CONFIGURATION}/bench-worker}")"
BENCH_WORKER_DIR="$(dirname "${BENCH_WORKER_BIN}")"
MLX_METALLIB="$(repository_path \
  "${MLXFAST_MLX_METALLIB:-${BENCH_WORKER_DIR}/mlx.metallib}")"
SOURCE_RESOURCE_BUNDLE="${BENCH_WORKER_DIR}/mlx-swift-lm_MLXLMCommon.bundle"

# DESTINATION paths -- the FIXED location benchd resolves.
STAGED_WORKER_BIN="$(repository_path ".build/${BUILD_CONFIGURATION}/bench-worker")"
STAGED_DIR="$(dirname "${STAGED_WORKER_BIN}")"
STAGED_METALLIB="${STAGED_DIR}/mlx.metallib"
PAGED_ATTENTION_SOURCE="$(repository_path \
  "Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/pagedattention.metal")"
STAGED_PAGED_ATTENTION="${STAGED_DIR}/pagedattention.metal"
QWEN4_METAL_SOURCE_DIR="$(repository_path \
  "Vendor/mlx-swift-lm/Libraries/MLXLMCommon/Resources/Qwen4Metal")"
STAGED_RESOURCE_BUNDLE="${STAGED_DIR}/mlx-swift-lm_MLXLMCommon.bundle"
MLX_METALLIB_FINGERPRINT="${MLX_METALLIB}.fingerprint"
STAGED_METALLIB_FINGERPRINT="${STAGED_METALLIB}.fingerprint"

# ---------------------------------------------------------------------------
# Phase 1: Validate ALL inputs before mutating ANY file in STAGED_DIR.
# ---------------------------------------------------------------------------
if [[ ! -x "${BENCH_WORKER_BIN}" || ! -f "${BENCH_WORKER_BIN}" ]]; then
  echo "stage-bench-worker.sh: scored engine missing or not executable: ${BENCH_WORKER_BIN}" >&2
  echo "stage-bench-worker.sh: build it first (setup.sh, or swift build -c ${BUILD_CONFIGURATION} --scratch-path .build-worker --product bench-worker)" >&2
  exit 1
fi

if [[ ! -f "${PAGED_ATTENTION_SOURCE}" || -L "${PAGED_ATTENTION_SOURCE}" ]]; then
  echo "stage-bench-worker.sh: paged-attention Metal source missing or symlink in vendored fork: ${PAGED_ATTENTION_SOURCE}" >&2
  exit 1
fi

if [[ ! -d "${QWEN4_METAL_SOURCE_DIR}" || -L "${QWEN4_METAL_SOURCE_DIR}" ]]; then
  echo "stage-bench-worker.sh: Qwen4Metal resources missing or symlink in vendored fork: ${QWEN4_METAL_SOURCE_DIR}" >&2
  exit 1
fi

QWEN4_REQUIRED_HEADERS=(gemm.metal quantized_utils.metal quantized.metal)
for qwen4_header in "${QWEN4_REQUIRED_HEADERS[@]}"; do
  src_hdr="${QWEN4_METAL_SOURCE_DIR}/${qwen4_header}"
  if [[ ! -s "${src_hdr}" || -L "${src_hdr}" ]]; then
    echo "stage-bench-worker.sh: protected Qwen4Metal/${qwen4_header} missing or symlink: ${src_hdr}" >&2
    exit 1
  fi
done

if [[ -L "${SOURCE_RESOURCE_BUNDLE}" ]]; then
  echo "stage-bench-worker.sh: scratch resource bundle must not be a symlink: ${SOURCE_RESOURCE_BUNDLE}" >&2
  exit 1
fi
if [[ -e "${SOURCE_RESOURCE_BUNDLE}" && ! -d "${SOURCE_RESOURCE_BUNDLE}" ]]; then
  echo "stage-bench-worker.sh: scratch resource bundle must be a directory: ${SOURCE_RESOURCE_BUNDLE}" >&2
  exit 1
fi
if [[ -d "${SOURCE_RESOURCE_BUNDLE}" ]]; then
  if [[ -n "$(find "${SOURCE_RESOURCE_BUNDLE}" -type l -print -quit 2>/dev/null)" ]]; then
    echo "stage-bench-worker.sh: scratch resource bundle contains symlink(s): ${SOURCE_RESOURCE_BUNDLE}" >&2
    exit 1
  fi

  bundle_layout=""
  bundle_qwen4_dir=""
  if [[ -d "${SOURCE_RESOURCE_BUNDLE}/Qwen4Metal" && ! -e "${SOURCE_RESOURCE_BUNDLE}/Contents" ]]; then
    bundle_layout="flat"
    bundle_qwen4_dir="${SOURCE_RESOURCE_BUNDLE}/Qwen4Metal"
  elif [[ -d "${SOURCE_RESOURCE_BUNDLE}/Contents/Resources/Qwen4Metal" && ! -e "${SOURCE_RESOURCE_BUNDLE}/Qwen4Metal" ]]; then
    bundle_layout="macos"
    bundle_qwen4_dir="${SOURCE_RESOURCE_BUNDLE}/Contents/Resources/Qwen4Metal"
  else
    echo "stage-bench-worker.sh: scratch resource bundle missing valid Qwen4Metal layout: ${SOURCE_RESOURCE_BUNDLE}" >&2
    exit 1
  fi

  # Strict whole-bundle allowlist: reject ANY unexpected file or directory
  # anywhere inside the scratch bundle (not only inside Qwen4Metal/).
  while IFS= read -r -d '' entry; do
    rel="${entry#"${SOURCE_RESOURCE_BUNDLE}"/}"
    if [[ "${bundle_layout}" == "flat" ]]; then
      case "${rel}" in
        Qwen4Metal)
          [[ -d "${entry}" ]] || { echo "stage-bench-worker.sh: scratch resource bundle Qwen4Metal must be a directory: ${entry}" >&2; exit 1; }
          ;;
        Qwen4Metal/gemm.metal|Qwen4Metal/quantized_utils.metal|Qwen4Metal/quantized.metal)
          [[ -f "${entry}" ]] || { echo "stage-bench-worker.sh: scratch resource bundle entry must be a regular file: ${entry}" >&2; exit 1; }
          ;;
        Qwen4Metal/LICENSE)
          if [[ ! -f "${entry}" || ! -f "${QWEN4_METAL_SOURCE_DIR}/LICENSE" ]] || ! cmp -s "${QWEN4_METAL_SOURCE_DIR}/LICENSE" "${entry}"; then
            echo "stage-bench-worker.sh: scratch resource bundle Qwen4Metal/LICENSE drifted from protected vendored source: ${entry}" >&2
            exit 1
          fi
          ;;
        pagedattention.metal)
          if [[ ! -f "${entry}" ]] || ! cmp -s "${PAGED_ATTENTION_SOURCE}" "${entry}"; then
            echo "stage-bench-worker.sh: scratch resource bundle pagedattention.metal drifted from protected vendored source: ${entry}" >&2
            exit 1
          fi
          ;;
        Info.plist)
          [[ -f "${entry}" ]] || { echo "stage-bench-worker.sh: scratch resource bundle Info.plist must be a regular file: ${entry}" >&2; exit 1; }
          ;;
        *)
          echo "stage-bench-worker.sh: scratch resource bundle contains unexpected entry '${rel}': ${entry}" >&2
          exit 1
          ;;
      esac
    else
      case "${rel}" in
        Contents|Contents/Resources|Contents/Resources/Qwen4Metal)
          [[ -d "${entry}" ]] || { echo "stage-bench-worker.sh: scratch resource bundle entry must be a directory: ${entry}" >&2; exit 1; }
          ;;
        Contents/Info.plist)
          [[ -f "${entry}" ]] || { echo "stage-bench-worker.sh: scratch resource bundle Info.plist must be a regular file: ${entry}" >&2; exit 1; }
          ;;
        Contents/Resources/pagedattention.metal)
          if [[ ! -f "${entry}" ]] || ! cmp -s "${PAGED_ATTENTION_SOURCE}" "${entry}"; then
            echo "stage-bench-worker.sh: scratch resource bundle pagedattention.metal drifted from protected vendored source: ${entry}" >&2
            exit 1
          fi
          ;;
        Contents/Resources/Qwen4Metal/gemm.metal|Contents/Resources/Qwen4Metal/quantized_utils.metal|Contents/Resources/Qwen4Metal/quantized.metal)
          [[ -f "${entry}" ]] || { echo "stage-bench-worker.sh: scratch resource bundle entry must be a regular file: ${entry}" >&2; exit 1; }
          ;;
        Contents/Resources/Qwen4Metal/LICENSE)
          if [[ ! -f "${entry}" || ! -f "${QWEN4_METAL_SOURCE_DIR}/LICENSE" ]] || ! cmp -s "${QWEN4_METAL_SOURCE_DIR}/LICENSE" "${entry}"; then
            echo "stage-bench-worker.sh: scratch resource bundle Qwen4Metal/LICENSE drifted from protected vendored source: ${entry}" >&2
            exit 1
          fi
          ;;
        *)
          echo "stage-bench-worker.sh: scratch resource bundle contains unexpected entry '${rel}': ${entry}" >&2
          exit 1
          ;;
      esac
    fi
  done < <(find "${SOURCE_RESOURCE_BUNDLE}" -mindepth 1 -print0)

  # Every required header in the scratch bundle must be byte-identical to the
  # protected vendored source.
  for qwen4_header in "${QWEN4_REQUIRED_HEADERS[@]}"; do
    b_hdr="${bundle_qwen4_dir}/${qwen4_header}"
    if [[ ! -f "${b_hdr}" || -L "${b_hdr}" ]]; then
      echo "stage-bench-worker.sh: scratch resource bundle missing regular Qwen4Metal/${qwen4_header}: ${b_hdr}" >&2
      exit 1
    fi
    if ! cmp -s "${QWEN4_METAL_SOURCE_DIR}/${qwen4_header}" "${b_hdr}"; then
      echo "stage-bench-worker.sh: scratch resource bundle Qwen4Metal/${qwen4_header} drifted from protected vendored source: ${b_hdr}" >&2
      exit 1
    fi
  done
fi

if [[ "${MLXFAST_SKIP_MLX_METALLIB:-0}" == "1" ]]; then
  metallib_staged=0
else
  if [[ ! -f "${MLX_METALLIB}" ]]; then
    echo "stage-bench-worker.sh: mlx.metallib missing next to the scored engine: ${MLX_METALLIB}" >&2
    echo "stage-bench-worker.sh: build it first (tools/build-mlx-metallib.sh)" >&2
    exit 1
  fi
  if [[ ! -f "${MLX_METALLIB_FINGERPRINT}" ]]; then
    echo "stage-bench-worker.sh: the metallib fingerprint sidecar is missing beside the scored engine: ${MLX_METALLIB_FINGERPRINT}" >&2
    echo "stage-bench-worker.sh: the harness reads it at <staged metallib>.fingerprint, and a metallib with no sidecar fails that check; rebuild the metallib (tools/build-mlx-metallib.sh), which publishes both" >&2
    exit 1
  fi
  metallib_staged=1
fi

# ---------------------------------------------------------------------------
# Phase 2: Prepare ALL temporary artifacts BEFORE switching ANY live path in
# STAGED_DIR, and roll back any switched paths on publication failure so a
# partial copy or interruption can never leave a mixed installation.
# ---------------------------------------------------------------------------
mkdir -p "${STAGED_DIR}"

stage_pid="$$"
staged_worker_tmp="${STAGED_WORKER_BIN}.tmp.${stage_pid}"
staged_paged_tmp="${STAGED_PAGED_ATTENTION}.tmp.${stage_pid}"
staged_bundle_tmp="${STAGED_RESOURCE_BUNDLE}.tmp.${stage_pid}"
staged_metallib_tmp="${STAGED_METALLIB}.tmp.${stage_pid}"
staged_fp_tmp="${STAGED_METALLIB_FINGERPRINT}.tmp.${stage_pid}"

staged_worker_bak="${STAGED_WORKER_BIN}.bak.${stage_pid}"
staged_paged_bak="${STAGED_PAGED_ATTENTION}.bak.${stage_pid}"
staged_bundle_bak="${STAGED_RESOURCE_BUNDLE}.bak.${stage_pid}"
staged_metallib_bak="${STAGED_METALLIB}.bak.${stage_pid}"
staged_fp_bak="${STAGED_METALLIB_FINGERPRINT}.bak.${stage_pid}"

PUBLISH_COMMITTED=0
SWITCHED_PATHS=()

rollback_staging() {
  trap '' INT TERM
  if [[ "${PUBLISH_COMMITTED}" == "1" ]]; then
    rm -rf "${staged_worker_tmp}" "${staged_paged_tmp}" "${staged_bundle_tmp}" \
           "${staged_metallib_tmp}" "${staged_fp_tmp}" \
           "${staged_worker_bak}" "${staged_paged_bak}" "${staged_bundle_bak}" \
           "${staged_metallib_bak}" "${staged_fp_bak}" 2>/dev/null || true
    return 0
  fi

  local idx
  for (( idx=${#SWITCHED_PATHS[@]}-1; idx>=0; idx-- )); do
    local target="${SWITCHED_PATHS[idx]}"
    local src="${target}.tmp.${stage_pid}"
    local bak="${target}.bak.${stage_pid}"
    if [[ -e "${bak}" || -L "${bak}" ]]; then
      # Original artifact was moved to bak: remove any replacement at target
      # and restore bak. If restore fails, PRESERVE bak on disk (never delete).
      if [[ -e "${target}" || -L "${target}" ]]; then
        rm -rf "${target}" || {
          echo "stage-bench-worker.sh: rollback could not clear ${target}; preserving backup at ${bak}" >&2
          continue
        }
      fi
      if ! mv -f "${bak}" "${target}"; then
        echo "stage-bench-worker.sh: rollback could not restore ${target}; preserving backup at ${bak}" >&2
      fi
    elif [[ ! -e "${src}" && ! -L "${src}" ]]; then
      # No prior target existed and src was already moved into target: remove
      # the newly created target so nothing partial remains.
      rm -rf "${target}" 2>/dev/null || true
    fi
  done

  rm -rf "${staged_worker_tmp}" "${staged_paged_tmp}" "${staged_bundle_tmp}" \
         "${staged_metallib_tmp}" "${staged_fp_tmp}" 2>/dev/null || true
}
trap rollback_staging EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# 2a. Prepare every replacement outside live paths.
need_worker_replace=0
if [[ ! "${BENCH_WORKER_BIN}" -ef "${STAGED_WORKER_BIN}" ]]; then
  need_worker_replace=1
  # Atomic replace via a new inode: macOS ARM64 AMFI invalidates cached code
  # signatures (SIGKILL / exit 137) when cp -f overwrites an existing Mach-O
  # executable in place.
  rm -f "${staged_worker_tmp}"
  cp -f "${BENCH_WORKER_BIN}" "${staged_worker_tmp}"
  chmod +x "${staged_worker_tmp}"
fi

rm -f "${staged_paged_tmp}"
cp -f "${PAGED_ATTENTION_SOURCE}" "${staged_paged_tmp}"

# Always prepare a clean regular-file bundle from the verified protected sources.
rm -rf "${staged_bundle_tmp}"
mkdir -p "${staged_bundle_tmp}/Qwen4Metal"
for qwen4_header in "${QWEN4_REQUIRED_HEADERS[@]}"; do
  cp -f "${QWEN4_METAL_SOURCE_DIR}/${qwen4_header}" "${staged_bundle_tmp}/Qwen4Metal/${qwen4_header}"
  if [[ ! -s "${staged_bundle_tmp}/Qwen4Metal/${qwen4_header}" || -L "${staged_bundle_tmp}/Qwen4Metal/${qwen4_header}" ]]; then
    echo "stage-bench-worker.sh: staged resource bundle is missing regular Qwen4Metal/${qwen4_header}: ${STAGED_RESOURCE_BUNDLE}" >&2
    exit 1
  fi
done
if [[ -f "${QWEN4_METAL_SOURCE_DIR}/LICENSE" && ! -L "${QWEN4_METAL_SOURCE_DIR}/LICENSE" ]]; then
  cp -f "${QWEN4_METAL_SOURCE_DIR}/LICENSE" "${staged_bundle_tmp}/Qwen4Metal/LICENSE"
fi

need_metallib_replace=0
if [[ "${metallib_staged}" == "1" && ! "${MLX_METALLIB}" -ef "${STAGED_METALLIB}" ]]; then
  need_metallib_replace=1
  rm -f "${staged_metallib_tmp}" "${staged_fp_tmp}"
  cp -f "${MLX_METALLIB}" "${staged_metallib_tmp}"
  cp -f "${MLX_METALLIB_FINGERPRINT}" "${staged_fp_tmp}"
fi

# 2b. Switch prepared replacements into live paths with backup + rollback,
# publishing the executable LAST so bench-worker never observes older siblings.
switch_into_place() {
  local src="$1"
  local dst="$2"
  local bak="${dst}.bak.${stage_pid}"
  rm -rf "${bak}"
  # Single atomic journal append BEFORE moving dst to bak (src is always
  # "${dst}.tmp.${stage_pid}"), so an interruption at any point restores bak.
  SWITCHED_PATHS+=("${dst}")
  if [[ -e "${dst}" || -L "${dst}" ]]; then
    mv -f "${dst}" "${bak}"
  fi
  mv -f "${src}" "${dst}"
}

switch_into_place "${staged_paged_tmp}" "${STAGED_PAGED_ATTENTION}"
switch_into_place "${staged_bundle_tmp}" "${STAGED_RESOURCE_BUNDLE}"
if [[ "${need_metallib_replace}" == "1" ]]; then
  switch_into_place "${staged_metallib_tmp}" "${STAGED_METALLIB}"
  switch_into_place "${staged_fp_tmp}" "${STAGED_METALLIB_FINGERPRINT}"
fi
if [[ "${need_worker_replace}" == "1" ]]; then
  switch_into_place "${staged_worker_tmp}" "${STAGED_WORKER_BIN}"
else
  chmod +x "${STAGED_WORKER_BIN}"
fi

PUBLISH_COMMITTED=1

if [[ "${metallib_staged}" == "1" ]]; then
  echo "stage-bench-worker.sh: staged ${STAGED_WORKER_BIN} with sibling mlx.metallib, its fingerprint sidecar, pagedattention.metal and mlx-swift-lm_MLXLMCommon.bundle for benchd"
elif [[ -f "${STAGED_METALLIB}" ]]; then
  echo "stage-bench-worker.sh: staged ${STAGED_WORKER_BIN} with pagedattention.metal and mlx-swift-lm_MLXLMCommon.bundle; MLXFAST_SKIP_MLX_METALLIB=1, kept the mlx.metallib already beside it"
else
  echo "stage-bench-worker.sh: staged ${STAGED_WORKER_BIN} with pagedattention.metal and mlx-swift-lm_MLXLMCommon.bundle; MLXFAST_SKIP_MLX_METALLIB=1 and no mlx.metallib is beside it, so a GPU run cannot succeed yet"
fi
