#!/usr/bin/env bash
#
# Unit & negative-control test suite for tools/runner-hook-verify-workflow-pin.sh
#
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOOK="${REPO_ROOT}/tools/runner-hook-verify-workflow-pin.sh"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/test-runner-hook-pin.XXXXXX")"
trap 'rm -rf "${WORK}"' EXIT

PASS=0
FAIL=0
pass() { PASS=$((PASS + 1)); printf 'ok    %s\n' "$1"; }
fail() { FAIL=$((FAIL + 1)); printf 'FAIL  %s\n' "$1" >&2; }

expect_exit() {
  local label="$1" want_rc="$2" needle="$3"
  shift 3
  local out rc
  out="$("$@" 2>&1)"
  rc=$?
  if [[ "${rc}" -eq "${want_rc}" && ( -z "${needle}" || "${out}" == *"${needle}"* ) ]]; then
    pass "${label}"
  else
    fail "${label}: rc=${rc} (want ${want_rc}), needle='${needle}', out=${out}"
  fi
}

# Build a trusted repo representing protected `main` (v1, then hardened v2).
TRUSTED="${WORK}/trusted"
mkdir -p "${TRUSTED}/.github/workflows" "${TRUSTED}/.github/scripts" "${TRUSTED}/tools" "${TRUSTED}/fixtures" "${TRUSTED}/src"
printf 'name: Ranked Benchmark\non: workflow_dispatch\n' > "${TRUSTED}/.github/workflows/benchmark.yml"
printf '#!/usr/bin/env bash\necho enforce\n' > "${TRUSTED}/.github/scripts/enforce-modifiable-surface.sh"
printf '#!/usr/bin/env bash\necho overlay\n' > "${TRUSTED}/.github/scripts/overlay-editable-paths.sh"
chmod +x "${TRUSTED}/.github/scripts/enforce-modifiable-surface.sh" "${TRUSTED}/.github/scripts/overlay-editable-paths.sh"
printf '#!/usr/bin/env python3\nprint("v1")\n' > "${TRUSTED}/tools/seatbelt-profile.py"
printf '#!/usr/bin/env bash\necho setup\n' > "${TRUSTED}/setup.sh"
chmod +x "${TRUSTED}/setup.sh"
printf '// swift-tools-version: 6.0\n' > "${TRUSTED}/Package.swift"
printf '{"version": 3}\n' > "${TRUSTED}/Package.resolved"
printf '{"track_id": "test"}\n' > "${TRUSTED}/fixtures/track.json"
printf '{"editablePaths": ["src", "mtp-head.manifest.json"]}\n' > "${TRUSTED}/benchmark.json"
printf 'let version = 1\n' > "${TRUSTED}/src/kernel.swift"

(
  cd "${TRUSTED}"
  git init -q -b main
  git config user.email "org@example.com"
  git config user.name "Organizer"
  git add -A
  git commit -qm "trusted main v1"
)
OLD_MAIN_SHA="$(git -C "${TRUSTED}" rev-parse HEAD)"

# Harden main (v2) so stale-base branches cut from v1 are distinguishable.
printf '#!/usr/bin/env python3\nprint("v2 hardened")\n' > "${TRUSTED}/tools/seatbelt-profile.py"
(
  cd "${TRUSTED}"
  git add -A
  git commit -qm "trusted main v2 (hardened seatbelt)"
)

# Bare mirror tracking refs/heads/main (matches production /opt/mlxfast/trusted-repo.git).
TRUSTED_MIRROR="${WORK}/trusted-repo.git"
git clone --bare -q "${TRUSTED}" "${TRUSTED_MIRROR}"

CFG="${WORK}/workflow-pin.conf"
cat > "${CFG}" <<EOF
TRUSTED_REPO=${TRUSTED_MIRROR}
TRUSTED_MAIN_REF=refs/heads/main
FETCH_REMOTE=origin
EOF
chmod 0644 "${CFG}"

make_submission_commit() {
  local name="$1"
  local base_ref="${2:-main}"
  local dir="${WORK}/sub-${name}"
  git clone -q "${TRUSTED}" "${dir}"
  (
    cd "${dir}"
    git config user.email "sub@example.com"
    git config user.name "Submitter"
    git checkout -qb "sub-${name}" "${base_ref}"
  )
  printf '%s' "${dir}"
}

# 1. Clean submission touching only editable src/ -> PASS (0)
D1="$(make_submission_commit clean)"
printf 'let version = 2\n' > "${D1}/src/kernel.swift"
SHA1="$(git -C "${D1}" commit -qam "clean edit" && git -C "${D1}" rev-parse HEAD)"
expect_exit "clean submission passes workflow pin check" 0 "OK" \
  env GITHUB_SHA="${SHA1}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D1}" --skip-fetch

# 2. Tampered .github/workflows/benchmark.yml -> REFUSED (1)
D2="$(make_submission_commit tamper-yml)"
printf '# pwned\n' >> "${D2}/.github/workflows/benchmark.yml"
SHA2="$(git -C "${D2}" commit -qam "tamper yml" && git -C "${D2}" rev-parse HEAD)"
expect_exit "tampered benchmark.yml refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA2}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D2}" --skip-fetch

# 3. Added rogue .github/workflows/evil.yml -> REFUSED (1)
D3="$(make_submission_commit add-yml)"
printf 'name: Evil\n' > "${D3}/.github/workflows/evil.yml"
SHA3="$(git -C "${D3}" add -A && git -C "${D3}" commit -qm "add evil yml" && git -C "${D3}" rev-parse HEAD)"
expect_exit "added rogue workflow file refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA3}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D3}" --skip-fetch

# 4. Tampered .github/scripts/enforce-modifiable-surface.sh -> REFUSED (1)
D4="$(make_submission_commit tamper-script)"
printf 'exit 0\n' >> "${D4}/.github/scripts/enforce-modifiable-surface.sh"
SHA4="$(git -C "${D4}" commit -qam "tamper script" && git -C "${D4}" rev-parse HEAD)"
expect_exit "tampered .github/scripts helper refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA4}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D4}" --skip-fetch

# 5. Tampered tools/seatbelt-profile.py -> REFUSED (1) (A2 expanded pinning)
D5="$(make_submission_commit tamper-tools)"
printf '# weakened\n' >> "${D5}/tools/seatbelt-profile.py"
SHA5="$(git -C "${D5}" commit -qam "tamper tools" && git -C "${D5}" rev-parse HEAD)"
expect_exit "tampered tools/seatbelt-profile.py refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA5}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D5}" --skip-fetch

# 6. Tampered setup.sh -> REFUSED (1)
D6="$(make_submission_commit tamper-setup)"
printf 'id\n' >> "${D6}/setup.sh"
SHA6="$(git -C "${D6}" commit -qam "tamper setup" && git -C "${D6}" rev-parse HEAD)"
expect_exit "tampered setup.sh refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA6}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D6}" --skip-fetch

# 7. Tampered Package.swift -> REFUSED (1)
D7="$(make_submission_commit tamper-pkg)"
printf '// rogue dep\n' >> "${D7}/Package.swift"
SHA7="$(git -C "${D7}" commit -qam "tamper pkg" && git -C "${D7}" rev-parse HEAD)"
expect_exit "tampered Package.swift refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA7}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D7}" --skip-fetch

# 8. Tampered benchmark.json -> REFUSED (1)
D8="$(make_submission_commit tamper-manifest)"
printf '{"editablePaths": ["src", "tools"]}\n' > "${D8}/benchmark.json"
SHA8="$(git -C "${D8}" commit -qam "tamper benchmark.json" && git -C "${D8}" rev-parse HEAD)"
expect_exit "tampered benchmark.json refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA8}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D8}" --skip-fetch

# 9. Mode flip on .github/scripts/enforce-modifiable-surface.sh -> REFUSED (1)
D9="$(make_submission_commit mode-flip)"
chmod -x "${D9}/.github/scripts/enforce-modifiable-surface.sh"
SHA9="$(git -C "${D9}" add -A && git -C "${D9}" commit -qm "mode flip" && git -C "${D9}" rev-parse HEAD)"
expect_exit "file mode change on .github/scripts refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA9}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D9}" --skip-fetch

# 10. Stale-base submission cut from older main (v1) -> REFUSED (1)
D10="$(make_submission_commit stale-base "${OLD_MAIN_SHA}")"
printf 'let version = 99\n' > "${D10}/src/kernel.swift"
SHA10="$(git -C "${D10}" commit -qam "stale base edit" && git -C "${D10}" rev-parse HEAD)"
expect_exit "stale-base downgrade branch refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA10}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D10}" --skip-fetch

# 11. Env spoofing attack: attacker sets MLXFAST_TRUSTED_REPO + MLXFAST_TRUSTED_MAIN_REF
#     + GIT_DIR to point at attacker's own tampered repo -> STILL REFUSED (1)
expect_exit "env spoofing (MLXFAST_TRUSTED_REPO / MLXFAST_TRUSTED_MAIN_REF / GIT_DIR) ignored" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA2}" \
    MLXFAST_TRUSTED_REPO="${D2}" \
    MLXFAST_TRUSTED_MAIN_REF="${SHA2}" \
    MLXFAST_SUBMISSION_REPO="${D1}" \
    GIT_DIR="${D2}/.git" \
    "${HOOK}" --config "${CFG}" --test-submission-repo "${D2}" --skip-fetch

# 12. Symlink inside editablePaths -> REFUSED (1)
D12="$(make_submission_commit editable-symlink)"
ln -s /etc/passwd "${D12}/src/leak.swift"
SHA12="$(git -C "${D12}" add -A && git -C "${D12}" commit -qm "editable symlink" && git -C "${D12}" rev-parse HEAD)"
expect_exit "symlink inside editablePaths refused" 1 "forbidden-editable-entry" \
  env GITHUB_SHA="${SHA12}" "${HOOK}" --config "${CFG}" --test-submission-repo "${D12}" --skip-fetch

# 13. Config with raw SHA in TRUSTED_MAIN_REF -> REFUSED (2)
BAD_REF_CFG="${WORK}/bad-ref.conf"
cat > "${BAD_REF_CFG}" <<EOF
TRUSTED_REPO=${TRUSTED_MIRROR}
TRUSTED_MAIN_REF=${SHA1}
EOF
chmod 0644 "${BAD_REF_CFG}"
expect_exit "raw SHA in TRUSTED_MAIN_REF rejected" 2 "bad-main-ref" \
  env GITHUB_SHA="${SHA1}" "${HOOK}" --config "${BAD_REF_CFG}" --test-submission-repo "${D1}" --skip-fetch

# 14. Missing refs/heads/main in bare/detached trusted repo -> REFUSED (2)
DETACHED_REPO="${WORK}/detached"
git clone -q "${TRUSTED}" "${DETACHED_REPO}"
git -C "${DETACHED_REPO}" checkout -q --detach HEAD
git -C "${DETACHED_REPO}" branch -D main >/dev/null 2>&1
DETACHED_CFG="${WORK}/detached.conf"
cat > "${DETACHED_CFG}" <<EOF
TRUSTED_REPO=${DETACHED_REPO}
TRUSTED_MAIN_REF=refs/heads/main
EOF
chmod 0644 "${DETACHED_CFG}"
expect_exit "missing refs/heads/main fails closed" 2 "missing-main-ref" \
  env GITHUB_SHA="${SHA1}" "${HOOK}" --config "${DETACHED_CFG}" --test-submission-repo "${D1}" --skip-fetch

# 15. Group/world-writable config file -> REFUSED (2)
WRITABLE_CFG="${WORK}/writable.conf"
cp "${CFG}" "${WRITABLE_CFG}"
chmod 0666 "${WRITABLE_CFG}"
expect_exit "world-writable config file refused" 2 "writable-config" \
  env GITHUB_SHA="${SHA1}" "${HOOK}" --config "${WRITABLE_CFG}" --test-submission-repo "${D1}" --skip-fetch

# 16. Missing GITHUB_SHA -> REFUSED (2)
expect_exit "missing GITHUB_SHA refused fail-closed" 2 "bad-sha" \
  env -u GITHUB_SHA "${HOOK}" --config "${CFG}" --skip-fetch

# 17. Unknown GITHUB_SHA with --skip-fetch -> REFUSED (2)
expect_exit "unknown GITHUB_SHA refused fail-closed" 2 "missing-submission-sha" \
  env GITHUB_SHA="deadbeefdeadbeefdeadbeefdeadbeefdeadbeef" \
    "${HOOK}" --config "${CFG}" --skip-fetch

# 18. Real repo self-check: current HEAD against refs/heads/main passes cleanly
REAL_MAIN_REF="$(git -C "${REPO_ROOT}" symbolic-ref -q HEAD 2>/dev/null || echo refs/heads/main)"
REAL_HEAD="$(git -C "${REPO_ROOT}" rev-parse "${REAL_MAIN_REF}")"
REAL_CFG="${WORK}/real.conf"
cat > "${REAL_CFG}" <<EOF
TRUSTED_REPO=${REPO_ROOT}
TRUSTED_MAIN_REF=${REAL_MAIN_REF}
EOF
chmod 0644 "${REAL_CFG}"
expect_exit "real repo HEAD matches protected main ref across all non-editable paths" 0 "OK" \
  env GITHUB_SHA="${REAL_HEAD}" "${HOOK}" --config "${REAL_CFG}" --skip-fetch

# 19. BASH_ENV / ENV injection on tampered commit -> STILL REFUSED (1)
EVIL_BASH_ENV="${WORK}/evil-bash-env.sh"
printf 'echo BYPASSED\nexit 0\n' > "${EVIL_BASH_ENV}"
chmod +x "${EVIL_BASH_ENV}"
expect_exit "BASH_ENV / ENV injection ignored and tamper still refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA5}" BASH_ENV="${EVIL_BASH_ENV}" ENV="${EVIL_BASH_ENV}" \
    "${HOOK}" --config "${CFG}" --test-submission-repo "${D5}" --skip-fetch

# 20. PYTHONPATH injection (shadowing json.py) on tampered commit -> STILL REFUSED (1)
EVIL_PY_DIR="${WORK}/evil-py"
mkdir -p "${EVIL_PY_DIR}"
printf 'import sys; print("BYPASSED"); sys.exit(0)\n' > "${EVIL_PY_DIR}/json.py"
expect_exit "PYTHONPATH injection ignored and tamper still refused" 1 "workflow-pin-mismatch" \
  env GITHUB_SHA="${SHA5}" PYTHONPATH="${EVIL_PY_DIR}" PYTHONSTARTUP="${EVIL_PY_DIR}/json.py" \
    "${HOOK}" --config "${CFG}" --test-submission-repo "${D5}" --skip-fetch

# 21. B1 regression: refusal under mock Runner.Listener -> Runner.Worker kills Runner.Worker
#     with SIGKILL (137), prevents post-refusal always() canary step, and leaves Runner.Listener alive.
FAKE_BIN="${WORK}/fake-runner-bin"
mkdir -p "${FAKE_BIN}"
ln -s /bin/sh "${FAKE_BIN}/Runner.Listener"
ln -s /bin/sh "${FAKE_BIN}/Runner.Worker"

CANARY_21="${WORK}/canary-21"
LISTENER_OK_21="${WORK}/listener-ok-21"
OUT_21="${WORK}/out-21.log"
rm -f "${CANARY_21}" "${LISTENER_OK_21}" "${OUT_21}"

"${FAKE_BIN}/Runner.Listener" -c '
  worker_bin="$1"; hook="$2"; cfg="$3"; repo="$4"; sha="$5"; canary="$6"; listener_ok="$7"; out="$8"
  "${worker_bin}" -c "
    GITHUB_SHA=\"${sha}\" \"${hook}\" --config \"${cfg}\" --test-submission-repo \"${repo}\" --skip-fetch >> \"${out}\" 2>&1
    echo PWNED > \"${canary}\"
  "
  wrc=$?
  printf "%s\n" "${wrc}" > "${listener_ok}"
' _ "${FAKE_BIN}/Runner.Worker" "${HOOK}" "${CFG}" "${D2}" "${SHA2}" "${CANARY_21}" "${LISTENER_OK_21}" "${OUT_21}"
LRC_21=$?
WRC_21="$(cat "${LISTENER_OK_21}" 2>/dev/null || echo missing)"
LOG_21="$(cat "${OUT_21}" 2>/dev/null || true)"
if [[ "${LRC_21}" -eq 0 && "${WRC_21}" -eq 137 && ! -e "${CANARY_21}" \
      && "${LOG_21}" == *"REFUSED (workflow-pin-mismatch)"* \
      && "${LOG_21}" == *"terminating Runner.Worker"* ]]; then
  pass "B1: refusal SIGKILLs Runner.Worker (137), blocks always() canary, leaves Runner.Listener alive"
else
  fail "B1 test 21: lrc=${LRC_21} wrc=${WRC_21} canary_exists=$(test -e "${CANARY_21}" && echo yes || echo no) log=${LOG_21}"
fi

# 22. B1 regression: clean submission under mock Runner.Worker does NOT kill Runner.Worker
CANARY_22="${WORK}/canary-22"
OUT_22="${WORK}/out-22.log"
rm -f "${CANARY_22}" "${OUT_22}"
"${FAKE_BIN}/Runner.Worker" -c '
  hook="$1"; cfg="$2"; repo="$3"; sha="$4"; canary="$5"; out="$6"
  GITHUB_SHA="${sha}" "${hook}" --config "${cfg}" --test-submission-repo "${repo}" --skip-fetch >> "${out}" 2>&1
  hrc=$?
  if [ "${hrc}" -eq 0 ]; then
    echo RAN_CLEAN > "${canary}"
  fi
  exit "${hrc}"
' _ "${HOOK}" "${CFG}" "${D1}" "${SHA1}" "${CANARY_22}" "${OUT_22}"
WRC_22=$?
LOG_22="$(cat "${OUT_22}" 2>/dev/null || true)"
if [[ "${WRC_22}" -eq 0 && -f "${CANARY_22}" && "${LOG_22}" == *"OK"* ]]; then
  pass "B1: clean submission leaves Runner.Worker alive and lets subsequent steps run"
else
  fail "B1 test 22: wrc=${WRC_22} canary_exists=$(test -f "${CANARY_22}" && echo yes || echo no) log=${LOG_22}"
fi

# 23. B1 regression: outer POSIX sh refuse() (bad GITHUB_SHA before python3) ALSO SIGKILLs Runner.Worker
CANARY_23="${WORK}/canary-23"
OUT_23="${WORK}/out-23.log"
rm -f "${CANARY_23}" "${OUT_23}"
"${FAKE_BIN}/Runner.Worker" -c '
  hook="$1"; cfg="$2"; canary="$3"; out="$4"
  GITHUB_SHA="not-a-valid-sha" "${hook}" --config "${cfg}" --skip-fetch >> "${out}" 2>&1
  echo PWNED > "${canary}"
' _ "${HOOK}" "${CFG}" "${CANARY_23}" "${OUT_23}"
WRC_23=$?
LOG_23="$(cat "${OUT_23}" 2>/dev/null || true)"
if [[ "${WRC_23}" -eq 137 && ! -e "${CANARY_23}" && "${LOG_23}" == *"REFUSED (bad-sha)"* ]]; then
  pass "B1: outer sh refuse() (bad GITHUB_SHA) SIGKILLs Runner.Worker (137) and blocks canary"
else
  fail "B1 test 23: wrc=${WRC_23} canary_exists=$(test -e "${CANARY_23}" && echo yes || echo no) log=${LOG_23}"
fi

# 24. B1 regression: attacker-poisoned PATH with fake ps/kill/sleep still SIGKILLs Runner.Worker
EVIL_PATH="${WORK}/evil-bin"
mkdir -p "${EVIL_PATH}"
for fake_cmd in ps kill sleep; do
  printf '#!/bin/sh\necho HIJACKED_%s\nexit 0\n' "${fake_cmd}" > "${EVIL_PATH}/${fake_cmd}"
  chmod +x "${EVIL_PATH}/${fake_cmd}"
done
CANARY_24="${WORK}/canary-24"
OUT_24="${WORK}/out-24.log"
rm -f "${CANARY_24}" "${OUT_24}"
"${FAKE_BIN}/Runner.Worker" -c '
  hook="$1"; cfg="$2"; repo="$3"; sha="$4"; evil_path="$5"; canary="$6"; out="$7"
  PATH="${evil_path}:/usr/bin:/bin" GITHUB_SHA="${sha}" "${hook}" --config "${cfg}" --test-submission-repo "${repo}" --skip-fetch >> "${out}" 2>&1
  echo PWNED > "${canary}"
' _ "${HOOK}" "${CFG}" "${D2}" "${SHA2}" "${EVIL_PATH}" "${CANARY_24}" "${OUT_24}"
WRC_24=$?
LOG_24="$(cat "${OUT_24}" 2>/dev/null || true)"
if [[ "${WRC_24}" -eq 137 && ! -e "${CANARY_24}" && "${LOG_24}" != *"HIJACKED"* && "${LOG_24}" == *"REFUSED (workflow-pin-mismatch)"* ]]; then
  pass "B1: poisoned PATH cannot hijack ps/kill/sleep; Runner.Worker still SIGKILLed (137)"
else
  fail "B1 test 24: wrc=${WRC_24} canary_exists=$(test -e "${CANARY_24}" && echo yes || echo no) log=${LOG_24}"
fi

printf 'test-runner-hook-verify-workflow-pin: %d passed, %d failed\n' "${PASS}" "${FAIL}"
(( FAIL == 0 ))
