#!/usr/bin/env bash
# Revert-proof for tools/stage-bench-worker.sh and its wiring into setup.sh.
#
# benchd resolves the scored worker at .build/release/bench-worker and
# loads mlx.metallib from that SAME directory. The worker is built in an isolated
# scratch root (.build-worker/release) with its metallib beside it, so setup.sh
# stages the finished set into .build/release. This suite asserts that staging
# actually lands that set -- binary, its sibling metallib AND the metallib's
# fingerprint sidecar -- at the benchd-resolved path, and that setup.sh invokes
# the staging step on both of its exit paths. It goes RED if the staging fix is
# reverted: the copy stops, the metallib or its sidecar is dropped, or the
# setup.sh call is removed.
#
# The sidecar matters because the harness reads the fingerprint record at
# <staged metallib>.fingerprint. A metallib staged without it fails that check
# with "no fingerprint record", which an official run treats as fatal, so a
# metallib present with no sidecar is a refusal here rather than a skip.
#
# Hermetic: no weights, no GPU, no network, no toolchain, no box. Each case copies
# the REAL tool into a throwaway repo root so its ROOT_DIR resolves there, then
# drives it with stub files under $TMPDIR.
#
# Usage: tools/test-bench-worker-staging.sh [-v]
set -uo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." >/dev/null && pwd -P)"
STAGE_TOOL="${REPO_ROOT}/tools/stage-bench-worker.sh"
SETUP_SH="${REPO_ROOT}/setup.sh"
VERBOSE=0
[[ "${1:-}" == "-v" ]] && VERBOSE=1

# Non-vacuity floor: a case deleted or short-circuited leaves the survivors green,
# so exit status alone cannot notice the suite shrinking. Raise this in the same
# commit that adds assertions.
EXPECTED_MIN_ASSERTIONS=14

WORK="$(mktemp -d "${TMPDIR:-/tmp}/rtw-staging.XXXXXX")"
trap 'rm -rf "${WORK}"' EXIT

PASSED=0
FAILED=0
FAILURES=()

pass() {
  PASSED=$((PASSED + 1))
  [[ "${VERBOSE}" == "1" ]] && echo "ok    $1"
  return 0
}

fail() {
  FAILED=$((FAILED + 1))
  FAILURES+=("$1")
  echo "FAIL  $1" >&2
}

assert_file() {
  if [[ -f "$1" ]]; then pass "$2"; else fail "$2 (missing: $1)"; fi
}

assert_executable() {
  if [[ -x "$1" ]]; then pass "$2"; else fail "$2 (not executable: $1)"; fi
}

assert_absent() {
  if [[ ! -e "$1" ]]; then pass "$2"; else fail "$2 (unexpectedly present: $1)"; fi
}

# Build a throwaway repo root containing a copy of the real staging tool, so its
# ROOT_DIR resolves into the sandbox. Prints the root path.
make_fake_root() {
  local root
  root="$(mktemp -d "${WORK}/root.XXXXXX")"
  mkdir -p "${root}/tools"
  cp "${STAGE_TOOL}" "${root}/tools/stage-bench-worker.sh"
  chmod +x "${root}/tools/stage-bench-worker.sh"
  # The vendored paged-attention Metal source and Qwen 4 Metal headers
  # compiled at runtime; staging copies them beside the worker.
  mkdir -p "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2/Paged"
  printf '// fake pagedattention.metal\n' \
    > "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/pagedattention.metal"
  mkdir -p "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/Resources/Qwen4Metal"
  printf '// fake gemm.metal\n' > "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/Resources/Qwen4Metal/gemm.metal"
  printf '// fake quantized_utils.metal\n' > "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/Resources/Qwen4Metal/quantized_utils.metal"
  printf '// fake quantized.metal\n' > "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/Resources/Qwen4Metal/quantized.metal"
  printf '%s\n' "${root}"
}

# Create the SOURCE set the build would have produced under the scratch root:
# the worker, its metallib, and the fingerprint sidecar build-mlx-metallib.sh
# publishes beside every metallib it writes.
FAKE_FINGERPRINT='mlxfast-metallib-fingerprint-v1 0000000000000000000000000000000000000000000000000000000000000000'
seed_source_pair() {
  local root="$1"
  mkdir -p "${root}/.build-worker/release"
  printf '#!/bin/sh\nexit 0\n' > "${root}/.build-worker/release/bench-worker"
  chmod +x "${root}/.build-worker/release/bench-worker"
  printf 'FAKE-METALLIB\n' > "${root}/.build-worker/release/mlx.metallib"
  printf '%s\n' "${FAKE_FINGERPRINT}" > "${root}/.build-worker/release/mlx.metallib.fingerprint"
}

# ---------------------------------------------------------------------------
# Case 1: the happy path stages the pair at the benchd-resolved location.
# ---------------------------------------------------------------------------
root="$(make_fake_root)"
seed_source_pair "${root}"
if "${root}/tools/stage-bench-worker.sh" >/dev/null 2>&1; then
  pass "staging exits 0 when the source pair is present"
else
  fail "staging exits 0 when the source pair is present"
fi
staged_bin="${root}/.build/release/bench-worker"
staged_metallib="${root}/.build/release/mlx.metallib"
assert_file "${staged_bin}" "worker staged at benchd path .build/release/bench-worker"
assert_executable "${staged_bin}" "staged worker keeps its execute bit"
# The metallib-adjacency check run-parity.sh enforces: metallib beside the binary.
assert_file "${staged_metallib}" "mlx.metallib staged as the worker's sibling"
assert_file "${root}/.build/release/pagedattention.metal" \
  "pagedattention.metal staged beside the worker (paged attention compiles it at runtime)"
assert_file "${root}/.build/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/gemm.metal" \
  "Qwen4Metal/gemm.metal staged inside sibling mlx-swift-lm_MLXLMCommon.bundle"
assert_file "${root}/.build/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/quantized_utils.metal" \
  "Qwen4Metal/quantized_utils.metal staged inside sibling mlx-swift-lm_MLXLMCommon.bundle"
assert_file "${root}/.build/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/quantized.metal" \
  "Qwen4Metal/quantized.metal staged inside sibling mlx-swift-lm_MLXLMCommon.bundle"
if cmp -s "${root}/.build/release/pagedattention.metal" \
     "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/pagedattention.metal"; then
  pass "staged pagedattention.metal is the vendored source, byte for byte"
else
  fail "staged pagedattention.metal is the vendored source, byte for byte"
fi
if [[ "$(dirname "${staged_bin}")" == "$(dirname "${staged_metallib}")" ]]; then
  pass "staged worker and mlx.metallib share one directory (run-parity adjacency)"
else
  fail "staged worker and mlx.metallib share one directory (run-parity adjacency)"
fi
# The fingerprint sidecar travels with the metallib: the harness reads the
# record at <staged metallib>.fingerprint, so it must be beside the STAGED one.
staged_fingerprint="${staged_metallib}.fingerprint"
assert_file "${staged_fingerprint}" \
  "mlx.metallib.fingerprint staged beside the staged metallib"
if [[ -f "${staged_fingerprint}" ]] && [[ "$(cat "${staged_fingerprint}")" == "${FAKE_FINGERPRINT}" ]]; then
  pass "the staged fingerprint record carries the source sidecar's bytes"
else
  fail "the staged fingerprint record carries the source sidecar's bytes (got: $(cat "${staged_fingerprint}" 2>/dev/null))"
fi
# The source scratch root is untouched (isolation preserved).
assert_file "${root}/.build-worker/release/bench-worker" \
  "scratch-root worker is left in place (build isolation preserved)"

# ---------------------------------------------------------------------------
# Case 2: fail-closed when the worker was never built.
# ---------------------------------------------------------------------------
root="$(make_fake_root)"
if "${root}/tools/stage-bench-worker.sh" >/dev/null 2>&1; then
  fail "staging fails when the worker binary is absent"
else
  pass "staging fails when the worker binary is absent"
fi
assert_absent "${root}/.build/release/bench-worker" \
  "nothing is staged when the worker binary is absent"

# ---------------------------------------------------------------------------
# Case 2b: fail-closed when the paged-attention Metal source is missing from
# the vendored fork, so a worker can never be staged without the resource its
# MTP leg needs.
# ---------------------------------------------------------------------------
root="$(make_fake_root)"
seed_source_pair "${root}"
rm -f "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/pagedattention.metal"
if "${root}/tools/stage-bench-worker.sh" >/dev/null 2>&1; then
  fail "staging fails when pagedattention.metal is missing from the vendored fork"
else
  pass "staging fails when pagedattention.metal is missing from the vendored fork"
fi

# ---------------------------------------------------------------------------
# Case 3: fail-closed when the metallib is missing (and skip is not set), so a
# worker can never be staged without its metallib.
# ---------------------------------------------------------------------------
root="$(make_fake_root)"
mkdir -p "${root}/.build-worker/release"
printf '#!/bin/sh\nexit 0\n' > "${root}/.build-worker/release/bench-worker"
chmod +x "${root}/.build-worker/release/bench-worker"
if "${root}/tools/stage-bench-worker.sh" >/dev/null 2>&1; then
  fail "staging fails when mlx.metallib is missing"
else
  pass "staging fails when mlx.metallib is missing"
fi

# ---------------------------------------------------------------------------
# Case 4: fail-closed when the metallib is there but its fingerprint sidecar is
# not. A missing sidecar is indistinguishable at the harness check from a
# tampered one, so staging refuses rather than staging a pair that will fail
# the check on the box.
# ---------------------------------------------------------------------------
root="$(make_fake_root)"
seed_source_pair "${root}"
rm -f "${root}/.build-worker/release/mlx.metallib.fingerprint"
out="$("${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
if [[ "${rc}" -ne 0 ]]; then
  pass "staging refuses when the metallib fingerprint sidecar is missing"
else
  fail "staging refuses when the metallib fingerprint sidecar is missing (exited 0)"
fi
if [[ "${out}" == *"fingerprint"* ]]; then
  pass "the refusal names the fingerprint sidecar"
else
  fail "the refusal names the fingerprint sidecar (got: ${out})"
fi
assert_absent "${root}/.build/release/mlx.metallib" \
  "no metallib is staged when its fingerprint sidecar is missing"

# ---------------------------------------------------------------------------
# Case 5: setup.sh invokes the staging step on BOTH exit paths, after the
# metallib wait. Catches a revert that drops the wiring while the tool survives.
# ---------------------------------------------------------------------------
# Count bare invocations only: the `()` definition line and the `tools/...` call
# inside the function body do not match this anchored, argument-free pattern.
invocations="$(grep -cE '^[[:space:]]*stage_bench_worker_for_benchd$' "${SETUP_SH}" || true)"
if [[ "${invocations}" -ge 2 ]]; then
  pass "setup.sh invokes stage_bench_worker_for_benchd on both exit paths"
else
  fail "setup.sh invokes stage_bench_worker_for_benchd on both exit paths (found ${invocations})"
fi
if grep -q 'tools/stage-bench-worker.sh' "${SETUP_SH}"; then
  pass "setup.sh's staging function calls tools/stage-bench-worker.sh"
else
  fail "setup.sh's staging function calls tools/stage-bench-worker.sh"
fi

# ---------------------------------------------------------------------------
# Case 6: fail-closed when the scratch resource bundle contains a symlink.
# ---------------------------------------------------------------------------
root="$(make_fake_root)"
seed_source_pair "${root}"
mkdir -p "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal"
for h in gemm.metal quantized_utils.metal quantized.metal; do
  cp -f "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/Resources/Qwen4Metal/${h}" \
        "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/${h}"
done
ln -s /etc/hosts "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/sneaky.metal"
out="$("${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
if [[ "${rc}" -ne 0 && "${out}" == *"symlink"* ]]; then
  pass "staging refuses scratch resource bundle containing a symlink"
else
  fail "staging should refuse symlink in scratch bundle (rc=${rc}, out=${out})"
fi
assert_absent "${root}/.build/release/mlx-swift-lm_MLXLMCommon.bundle" \
  "no resource bundle is staged after symlink refusal"

# ---------------------------------------------------------------------------
# Case 7: fail-closed when a scratch Qwen4Metal header drifts from vendored source.
# ---------------------------------------------------------------------------
root="$(make_fake_root)"
seed_source_pair "${root}"
mkdir -p "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal"
for h in gemm.metal quantized_utils.metal quantized.metal; do
  cp -f "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/Resources/Qwen4Metal/${h}" \
        "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/${h}"
done
printf '// tampered\n' >> "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/gemm.metal"
out="$("${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
if [[ "${rc}" -ne 0 && "${out}" == *"drifted"* ]]; then
  pass "staging refuses tampered Qwen4Metal header in scratch bundle"
else
  fail "staging should refuse tampered Qwen4Metal header (rc=${rc}, out=${out})"
fi
assert_absent "${root}/.build/release/mlx-swift-lm_MLXLMCommon.bundle" \
  "no resource bundle is staged after tamper refusal"

# ---------------------------------------------------------------------------
# Case 8: fail-closed when the scratch bundle carries unexpected extra files.
# ---------------------------------------------------------------------------
root="$(make_fake_root)"
seed_source_pair "${root}"
mkdir -p "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal"
for h in gemm.metal quantized_utils.metal quantized.metal; do
  cp -f "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/Resources/Qwen4Metal/${h}" \
        "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/${h}"
done
printf '// unexpected\n' > "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/extra.metal"
out="$("${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
if [[ "${rc}" -ne 0 && "${out}" == *"unexpected"* ]]; then
  pass "staging refuses unexpected extra file inside scratch Qwen4Metal dir"
else
  fail "staging should refuse unexpected file in scratch bundle (rc=${rc}, out=${out})"
fi
assert_absent "${root}/.build/release/mlx-swift-lm_MLXLMCommon.bundle" \
  "no resource bundle is staged after unexpected-file refusal"

# ---------------------------------------------------------------------------
# Case 9: fail-closed when an unexpected sibling file lives outside Qwen4Metal/
# inside the scratch bundle, leaving any pre-existing staged worker untouched.
# ---------------------------------------------------------------------------
root="$(make_fake_root)"
seed_source_pair "${root}"
"${root}/tools/stage-bench-worker.sh" >/dev/null 2>&1 || fail "case 9 baseline staging should succeed"
baseline_worker_before="$(cat "${root}/.build/release/bench-worker")"
baseline_inode_before="$(stat -f '%i' "${root}/.build/release/bench-worker")"

printf '#!/bin/sh\necho staged-worker-v2\n' > "${root}/.build-worker/release/bench-worker"
chmod +x "${root}/.build-worker/release/bench-worker"
mkdir -p "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal"
for h in gemm.metal quantized_utils.metal quantized.metal; do
  cp -f "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/Resources/Qwen4Metal/${h}" \
        "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/Qwen4Metal/${h}"
done
printf 'unexpected sibling\n' > "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/rogue.txt"
out="$("${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
if [[ "${rc}" -ne 0 && "${out}" == *"unexpected"* ]]; then
  pass "staging refuses unexpected sibling outside Qwen4Metal in scratch bundle"
else
  fail "staging should refuse unexpected sibling outside Qwen4Metal (rc=${rc}, out=${out})"
fi
if [[ "$(cat "${root}/.build/release/bench-worker")" == "${baseline_worker_before}" ]]; then
  pass "failed bundle validation leaves pre-existing staged bench-worker untouched"
else
  fail "failed bundle validation mutated pre-existing staged bench-worker"
fi

# ---------------------------------------------------------------------------
# Case 10: missing metallib fingerprint leaves pre-existing staged worker untouched,
# and valid repeat staging replaces bench-worker on a fresh inode (AMFI-safe).
# ---------------------------------------------------------------------------
rm -f "${root}/.build-worker/release/mlx-swift-lm_MLXLMCommon.bundle/rogue.txt"
rm -f "${root}/.build-worker/release/mlx.metallib.fingerprint"
out="$("${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
if [[ "${rc}" -ne 0 && "${out}" == *"fingerprint"* ]]; then
  pass "staging refuses missing metallib fingerprint before mutating staged dir"
else
  fail "staging should refuse missing metallib fingerprint (rc=${rc}, out=${out})"
fi
if [[ "$(cat "${root}/.build/release/bench-worker")" == "${baseline_worker_before}" ]]; then
  pass "failed metallib validation leaves pre-existing staged bench-worker untouched"
else
  fail "failed metallib validation mutated pre-existing staged bench-worker"
fi

printf 'fp-v2\n' > "${root}/.build-worker/release/mlx.metallib.fingerprint"
out="$("${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
if [[ "${rc}" -eq 0 ]]; then
  pass "repeat staging succeeds once all inputs are valid"
else
  fail "repeat staging failed (rc=${rc}, out=${out})"
fi
repeat_inode_after="$(stat -f '%i' "${root}/.build/release/bench-worker")"
if [[ "${repeat_inode_after}" != "${baseline_inode_before}" ]]; then
  pass "repeat staging replaces bench-worker via fresh inode (AMFI-safe)"
else
  fail "repeat staging overwrote bench-worker in place on inode ${baseline_inode_before}"
fi

# ---------------------------------------------------------------------------
# Case 11: prepare-phase I/O failure rolls back cleanly leaving prior staged
# files untouched and zero .tmp/.bak debris behind.
# ---------------------------------------------------------------------------
worker_v2="$(cat "${root}/.build/release/bench-worker")"
printf '#!/bin/sh\necho staged-worker-v3\n' > "${root}/.build-worker/release/bench-worker"
chmod +x "${root}/.build-worker/release/bench-worker"
chmod 000 "${root}/.build-worker/release/mlx.metallib"
out="$("${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
chmod 644 "${root}/.build-worker/release/mlx.metallib"
if [[ "${rc}" -ne 0 ]]; then
  pass "prepare-phase I/O failure exits non-zero"
else
  fail "prepare-phase I/O failure unexpectedly succeeded: ${out}"
fi
if [[ "$(cat "${root}/.build/release/bench-worker")" == "${worker_v2}" ]]; then
  pass "prepare-phase failure preserves prior staged bench-worker"
else
  fail "prepare-phase failure mutated prior staged bench-worker"
fi
leftover_tmp="$(find "${root}/.build/release" \( -name '*.tmp.*' -o -name '*.bak.*' \) -print)"
if [[ -z "${leftover_tmp}" ]]; then
  pass "prepare-phase failure leaves zero .tmp/.bak debris in staged dir"
else
  fail "prepare-phase failure left debris: ${leftover_tmp}"
fi

# ---------------------------------------------------------------------------
# Case 12: switch-phase failure (between backup move and replacement move, AND
# mid-sequence after earlier artifacts switched) rolls back ALL live artifacts
# cleanly; and if a restore fails, the backup is preserved on disk.
# ---------------------------------------------------------------------------
shim_dir="${root}/mv-shim"
mkdir -p "${shim_dir}"
cat > "${shim_dir}/mv" <<'SHIM'
#!/usr/bin/env bash
# Inspect only the SOURCE operand of `mv [-f] <src> <dst>`.
src=""
for arg in "$@"; do
  case "${arg}" in
    -*) continue ;;
    *) src="${arg}"; break ;;
  esac
done
if [[ -n "${MV_FAIL_ON_SRC_GLOB:-}" ]]; then
  case "${src}" in
    ${MV_FAIL_ON_SRC_GLOB})
      echo "injected mv failure on src ${src}" >&2
      exit 1
      ;;
  esac
fi
if [[ -n "${MV_FAIL_RESTORE_GLOB:-}" ]]; then
  case "${src}" in
    ${MV_FAIL_RESTORE_GLOB})
      echo "injected rollback mv failure on src ${src}" >&2
      exit 1
      ;;
  esac
fi
if [[ -n "${MV_SIGTERM_ON_SRC_GLOB:-}" ]]; then
  case "${src}" in
    ${MV_SIGTERM_ON_SRC_GLOB})
      kill -TERM "${PPID}"
      sleep 1
      exit 143
      ;;
  esac
fi
exec /bin/mv "$@"
SHIM
chmod +x "${shim_dir}/mv"

orig_paged="$(cat "${root}/.build/release/pagedattention.metal")"
orig_fp="$(cat "${root}/.build/release/mlx.metallib.fingerprint")"
orig_worker="$(cat "${root}/.build/release/bench-worker")"
printf '// paged-v3\n' > "${root}/Vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2/Paged/pagedattention.metal"
printf 'fp-v3\n' > "${root}/.build-worker/release/mlx.metallib.fingerprint"
printf '#!/bin/sh\necho staged-worker-v3\n' > "${root}/.build-worker/release/bench-worker"
chmod +x "${root}/.build-worker/release/bench-worker"

# 12a. Fail right after pagedattention.metal is moved to .bak (on moving .tmp -> live).
out="$(PATH="${shim_dir}:${PATH}" MV_FAIL_ON_SRC_GLOB='*pagedattention.metal.tmp.*' "${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
if [[ "${rc}" -ne 0 && "$(cat "${root}/.build/release/pagedattention.metal")" == "${orig_paged}" && "$(cat "${root}/.build/release/bench-worker")" == "${orig_worker}" ]]; then
  pass "switch-phase failure after backup move restores original pagedattention.metal and preserves worker"
else
  fail "switch-phase backup-boundary rollback failed (rc=${rc}, out=${out})"
fi

# 12b. Fail late in switch sequence (after pagedattention, bundle, metallib switched, failing on worker .tmp -> live).
out="$(PATH="${shim_dir}:${PATH}" MV_FAIL_ON_SRC_GLOB='*bench-worker.tmp.*' "${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
if [[ "${rc}" -ne 0 && "$(cat "${root}/.build/release/pagedattention.metal")" == "${orig_paged}" && "$(cat "${root}/.build/release/mlx.metallib.fingerprint")" == "${orig_fp}" && "$(cat "${root}/.build/release/bench-worker")" == "${orig_worker}" ]]; then
  pass "late switch-phase failure rolls back all earlier switched artifacts to prior set"
else
  fail "late switch-phase rollback failed (rc=${rc}, out=${out})"
fi
leftover_12b="$(find "${root}/.build/release" \( -name '*.tmp.*' -o -name '*.bak.*' \) -print)"
if [[ -z "${leftover_12b}" ]]; then
  pass "successful switch-phase rollback leaves zero .tmp/.bak debris"
else
  fail "switch-phase rollback left debris: ${leftover_12b}"
fi

# 12c. If rollback restore itself fails, preserve the backup on disk (never delete it).
out="$(PATH="${shim_dir}:${PATH}" MV_FAIL_ON_SRC_GLOB='*pagedattention.metal.tmp.*' MV_FAIL_RESTORE_GLOB='*pagedattention.metal.bak.*' "${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
preserved_bak="$(find "${root}/.build/release" -maxdepth 1 -name 'pagedattention.metal.bak.*' -print)"
if [[ "${rc}" -ne 0 && -n "${preserved_bak}" && "$(cat "${preserved_bak}")" == "${orig_paged}" ]]; then
  pass "failed rollback restore preserves backup artifact on disk instead of deleting it"
else
  fail "failed rollback restore should preserve backup (rc=${rc}, bak=${preserved_bak}, out=${out})"
fi
# Restore preserved backup so 12d starts from a clean staged baseline.
mv -f "${preserved_bak}" "${root}/.build/release/pagedattention.metal"

# 12d. SIGTERM delivered mid-switch (after pagedattention.metal switched, while
# starting the second artifact switch) rolls back cleanly with no unbound vars.
out="$(PATH="${shim_dir}:${PATH}" MV_SIGTERM_ON_SRC_GLOB='*mlx-swift-lm_MLXLMCommon.bundle' "${root}/tools/stage-bench-worker.sh" 2>&1)"
rc=$?
leftover_12d="$(find "${root}/.build/release" \( -name '*.tmp.*' -o -name '*.bak.*' \) -print)"
if [[ "${rc}" -ne 0 && "${out}" != *"unbound variable"* && "$(cat "${root}/.build/release/pagedattention.metal")" == "${orig_paged}" && "$(cat "${root}/.build/release/bench-worker")" == "${orig_worker}" && -z "${leftover_12d}" ]]; then
  pass "SIGTERM mid-switch rolls back prior switched artifact cleanly with zero unbound vars or debris"
else
  fail "SIGTERM mid-switch rollback failed (rc=${rc}, leftover=${leftover_12d}, out=${out})"
fi

# 12e. Interrupt immediately after the 2nd destination is journaled in
# switch_into_place (before the next statement runs). This specifically catches
# any reintroduction of a second parallel rollback array that could be unbound
# under `set -u` when SIGTERM arrives between journal appends.
sandbox_12e="${root}/journal-boundary"
mkdir -p "${sandbox_12e}"
printf 'orig-a\n' > "${sandbox_12e}/a"
printf 'orig-b\n' > "${sandbox_12e}/b"
out="$(/bin/bash -u -e -o pipefail -c '
  script_path="$1"
  box="$2"
  stage_pid="$$"
  staged_worker_tmp="${box}/unused-w.tmp.${stage_pid}"
  staged_paged_tmp="${box}/a.tmp.${stage_pid}"
  staged_bundle_tmp="${box}/b.tmp.${stage_pid}"
  staged_metallib_tmp="${box}/unused-m.tmp.${stage_pid}"
  staged_fp_tmp="${box}/unused-f.tmp.${stage_pid}"
  staged_worker_bak="${box}/unused-w.bak.${stage_pid}"
  staged_paged_bak="${box}/a.bak.${stage_pid}"
  staged_bundle_bak="${box}/b.bak.${stage_pid}"
  staged_metallib_bak="${box}/unused-m.bak.${stage_pid}"
  staged_fp_bak="${box}/unused-f.bak.${stage_pid}"
  printf "new-a\n" > "${staged_paged_tmp}"
  printf "new-b\n" > "${staged_bundle_tmp}"

  # Extract verbatim rollback_staging, switch_into_place, and journal init from stage-bench-worker.sh
  eval "$(python3 - "$script_path" <<PY
import sys
src = open(sys.argv[1]).read()
start = src.index("PUBLISH_COMMITTED=0")
end = src.index("# 2a. Prepare every replacement")
block1 = src[start:end]
s2 = src.index("switch_into_place() {")
e2 = src.index("\nswitch_into_place ", s2)
block2 = src[s2:e2]
print(block1)
print(block2)
PY
)"
  set -T
  prev_cmd=""
  fired=0
  on_debug() {
    if [[ "${fired}" -eq 0 && "${#SWITCHED_PATHS[@]}" -eq 2 && "${prev_cmd}" == *"SWITCHED_PATHS+="* ]]; then
      fired=1
      trap - DEBUG
      exit 143
    fi
    prev_cmd="${BASH_COMMAND}"
  }
  trap on_debug DEBUG

  switch_into_place "${staged_paged_tmp}" "${box}/a"
  switch_into_place "${staged_bundle_tmp}" "${box}/b"
' _ "${root}/tools/stage-bench-worker.sh" "${sandbox_12e}" 2>&1)"
rc=$?
leftover_12e="$(find "${sandbox_12e}" \( -name '*.tmp.*' -o -name '*.bak.*' \) -print)"
if [[ "${rc}" -eq 143 && "${out}" != *"unbound variable"* && "$(cat "${sandbox_12e}/a")" == "orig-a" && "$(cat "${sandbox_12e}/b")" == "orig-b" && -z "${leftover_12e}" ]]; then
  pass "immediate post-journal-append interruption rolls back first artifact cleanly with no unbound vars"
else
  fail "post-journal-append interruption failed (rc=${rc}, a=$(cat "${sandbox_12e}/a" 2>/dev/null), b=$(cat "${sandbox_12e}/b" 2>/dev/null), leftover=${leftover_12e}, out=${out})"
fi

# ---------------------------------------------------------------------------
# Trailer + non-vacuity floor.
# ---------------------------------------------------------------------------
echo "bench-worker-staging: ${PASSED} passed, ${FAILED} failed"
if [[ "${FAILED}" -ne 0 ]]; then
  echo "bench-worker-staging: FAILURES:" >&2
  printf '  - %s\n' "${FAILURES[@]}" >&2
  exit 1
fi
if [[ "${PASSED}" -lt "${EXPECTED_MIN_ASSERTIONS}" ]]; then
  echo "bench-worker-staging: ran only ${PASSED} assertions, expected at least ${EXPECTED_MIN_ASSERTIONS} -- the suite shrank" >&2
  exit 1
fi
exit 0
