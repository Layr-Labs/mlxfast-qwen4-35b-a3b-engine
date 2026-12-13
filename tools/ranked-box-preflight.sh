#!/usr/bin/env bash
#
# ranked-box-preflight.sh -- the fail-closed gate the ranked job runs BEFORE
# ./setup.sh and before any measurement, for track qwen4-35b-a3b-mlx-v1.
#
# WHAT IT IS FOR. The ranked job holds NO CREDENTIAL by design (bundles-no-keys:
# a box receives staged bundles, never keys), so the hidden material this track
# measures against cannot be fetched by the job itself -- it is staged onto the
# box out of band by the organizer. That moves the whole question from "can we
# download it" to "is what is on this box the pinned material". This script
# answers that question, and refuses when the answer is anything other than
# "yes, exactly".
#
# Every check below aborts before a score.json could exist. There is no
# degraded mode: the alternative to a verified staged asset is a non-zero exit,
# never a substituted, defaulted, or re-fetched one.
#
# THE STAGING CONVENTION IS THE EXISTING ONE, not a new one. The golden path
# comes from the runner process environment under the name
# tools/qwen4-35b-a3b-measure-and-score.sh already reads:
#
#   MLXFAST_QWEN38_GOLDEN_DIR          directory holding the timed-pool tapes
#                                      (the live goldens the run scores over
#                                      among them). The name is the FLEET's
#                                      golden-dir contract, which every box
#                                      script exports; it is not this track's
#                                      name and it is not renamed here.
#
# On a self-hosted runner it is set in the runner service environment by whoever
# stages the box; a `run:` step inherits it. Nothing here reads a GitHub secret,
# and nothing here reaches the network.
#
# PAIRED, WITH A PER-BOX BAND (organizer ruling 2026-09-08). This track scores TWO legs on
# the same box in the same job, over each live golden: a SERIAL-CONTROL leg
# on the organizer-staged reference tree and the CANDIDATE leg on the submission
# tree at its declared depth. The score is the LIVE ratio. Nothing stores a
# pair -- not the constants, not the fixture, not the golden. So this preflight
# verifies the staged pool tapes (and the live goldens among them), the fixture
# arm state, AND the two names the paired path needs on this box:
#
#   MLXFAST_BASELINE_WORKSPACE     the built reference tree, at the fixture's
#                                  baseline_reference_commit;
#   MLXFAST_BASELINE_CALIBRATION   this box's health band for the control leg.
#
# Section 6 holds both. Nothing here fetches or builds the reference tree: it is
# staged on the box out of band, the same way the goldens are.
#
# WHAT THE PINS ARE. fixtures/qwen4_35b_a3b_mlx_v1_track.json is trusted-side (not an
# editable path), and its timed_prompt_pool[] carries {r2_path, sha256, bytes}
# per tape plus hidden_correctness_golden's {sha256, bytes}. A staged file is
# accepted only when its byte count AND its sha256 equal the contract's -- byte
# count first, because a truncated stage is the common failure and naming it
# precisely is worth one `wc -c` (the same order tools/fetch-goldens.sh and
# tools/fetch-benchd.sh verify in).
#
# Usage:  tools/ranked-box-preflight.sh
# Exit:   0 every check passed
#         1 a check failed (message on stderr names which)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
CONTRACT="${REPO_ROOT}/fixtures/qwen4_35b_a3b_mlx_v1_track.json"

fail() {
  echo "ranked-box-preflight: REFUSING -- $*" >&2
  exit 1
}

ok() {
  echo "ok    $*"
}

# --- 0. tools ---------------------------------------------------------------
# jq is already a hard requirement of tools/qwen4-35b-a3b-measure-and-score.sh
# (it reads the fixture pins and trackId), so a box that cannot run this cannot
# finish a ranked run either.
command -v jq >/dev/null 2>&1 || fail "jq is required to read the track contract"
command -v shasum >/dev/null 2>&1 || fail "shasum is required to verify staged assets"
[[ -r "${CONTRACT}" ]] || fail "cannot read the track contract at ${CONTRACT}"
jq -e . >/dev/null 2>&1 < "${CONTRACT}" || fail "the track contract is not valid JSON: ${CONTRACT}"
ok "track contract readable and parses: fixtures/qwen4_35b_a3b_mlx_v1_track.json"

# --- 1. the job holds no credential -----------------------------------------
# The workflow references no secret (tools/ci-workflow-egress-scan.sh is the
# static half of that). This is the runtime half: a credential reaching the job
# through the RUNNER's environment would defeat the same invariant without ever
# appearing in the workflow file. R2 keys and a signer are what would let this
# job pull hidden material itself instead of measuring the staged bundle.
for var in R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY MLXFAST_QWEN38_R2_DOWNLOADER BENCHD_DIST_TOKEN; do
  eval "value=\${${var}:-}"
  # shellcheck disable=SC2154  # assigned by the eval above
  [[ -z "${value}" ]] || fail "${var} is set in the ranked job's environment; this job must hold no credential (boxes get staged bundles, never keys)"
done
ok "no R2 credential, signer, or dist token in the job environment"

# --- 2. no measurement-weakening override -----------------------------------
# Each of these is a real, local-debugging-only switch in this tree. On a
# ranked box any of them would silently change what is measured or what is
# accepted, so their presence is a refusal rather than a warning.
#
#   BENCHD                          tools/qwen4-35b-a3b-measure-and-score.sh honours a
#                                     caller-supplied benchd WITHOUT the
#                                     channel-manifest hash check (deliberate, for
#                                     benchd development) -- so on a ranked run
#                                     it is a way to measure against unpinned
#                                     scoring code.
#   MLXFAST_SKIP_WEIGHTS_DOWNLOAD /   setup.sh builds tools only and never
#   SKIP_MODEL_DOWNLOAD               obtains or verifies the checkpoint.
#   MLXFAST_LOCAL_COOL_GATE           disables the thermal gate.
#   MLXFAST_LOCAL_ALLOW_GOLDEN_DRIFT  publishes a timing estimate past a failed
#                                     public correctness gate.
#   MLXFAST_GPU_TEMP_CMD              displaces macmon as benchd's temperature
#                                     reader with an arbitrary shell command --
#                                     it is the FIRST branch of benchd's reader
#                                     discovery, ahead of MLXFAST_MACMON_BIN, so
#                                     `echo 20` set here would make every cool
#                                     gate pass instantly on a hot GPU.
#   BENCH_WORKER_RESIDENT_SOCKET      names an ALREADY-LOADED resident. The
#                                     paired run boots ONE resident PER LEG, and
#                                     benchd boots each from that leg's own
#                                     tree. A socket inherited from the runner
#                                     service environment would attach every
#                                     phase of BOTH legs to one resident, so the
#                                     reference leg would run on the candidate's
#                                     weights -- the exact failure of public run
#                                     34230122059, arriving through the box
#                                     instead of through the measure script.
for var in BENCHD BENCHCTL MLXFAST_SKIP_WEIGHTS_DOWNLOAD SKIP_MODEL_DOWNLOAD MLXFAST_LOCAL_COOL_GATE MLXFAST_LOCAL_ALLOW_GOLDEN_DRIFT MLXFAST_GPU_TEMP_CMD BENCH_WORKER_RESIDENT_SOCKET; do
  eval "value=\${${var}:-}"
  [[ -z "${value}" ]] || fail "${var} is set in the ranked job's environment; it weakens or bypasses what the ranked run measures"
done
ok "no measurement-weakening override in the job environment"

# --- 2b. the GPU temperature reader exists ----------------------------------
# THE ORGANIZER'S RULING 2026-08-26: no calibration without thermal control, and a
# missing reader REFUSES rather than silently self-disabling.
#
# This is the challenger's host-preflight line, same form, same variable:
#   test -x "${MLXFAST_MACMON}" || { echo "::error::macmon missing"; exit 1; }
# (Layr-Labs/qwen-3.8-mtp-challenge .github/workflows/qwen-mtp-ranked-benchmark.yml
# :1049, with the job-env pin at :218). The PATH differs on purpose: the
# challenger pins /opt/bench-runner/bin/macmon, its box's sudo-gated operator
# tree. This box has no /opt/bench-runner and needs none.
#
# WHY IT MUST BE LOUD HERE. The pinned benchd's own cool gate SKIPS with a
# warning when no reader resolves -- it returns GateState::SkippedNoReader
# (mlxfast-bench crates/benchd/src/coolgate.rs:253) rather than failing. That
# is correct for a participant's laptop and catastrophic for a ranked run: every
# timed leg would proceed ungated and the seal would look normal. Refusing here
# makes that path unreachable on this box.
#
# The default below is the same literal .github/workflows/benchmark.yml pins into
# MLXFAST_MACMON and MLXFAST_MACMON_BIN; it exists so a manual run of this script
# on the box checks the same file the ranked job will use.
MLXFAST_MACMON="${MLXFAST_MACMON:-${MLXFAST_MACMON_BIN:-/opt/homebrew/bin/macmon}}"
test -x "${MLXFAST_MACMON}" \
  || fail "macmon missing at ${MLXFAST_MACMON}: no GPU temperature reader, so the 50C cool-down gate would silently skip on every timed leg (benchd coolgate.rs:253). Install macmon or point MLXFAST_MACMON_BIN at it; this run measures nothing without thermal control"
ok "GPU temperature reader present and executable: ${MLXFAST_MACMON}"

# --- 2c. the reader is not frozen -------------------------------------------
# A reader that ALWAYS returns the same number passes every cool gate instantly,
# including on a hot GPU, and leaves a seal that looks perfect ("waited 0s" on
# every phase). Presence is therefore not enough: the sample has to be plausible
# and it has to be capable of moving. Mirrors the challenger's own implausible-
# reading guard (benchmark.sh:445-454, :871-886) with its <=5C floor.
#
# ORDER, AND WHY IT IS NOT A FLAKE: three quick samples first; a constant reading
# there is common on a genuinely idle box, so it is not by itself a refusal. Only
# if all three agree does it take three more, spread wider. Six identical
# readings across ~20s is a stuck sensor, not an idle one.
read_gpu_temp() {
  "${MLXFAST_MACMON}" pipe -s1 2>/dev/null | jq -r '.temp.gpu_temp_avg // empty' | head -1
}

first_temp="$(read_gpu_temp || true)"
[[ -n "${first_temp}" ]] \
  || fail "the temperature reader at ${MLXFAST_MACMON} produced no .temp.gpu_temp_avg sample; a reader that cannot be read is a missing reader"
[[ "$(jq -n --argjson t "${first_temp}" '$t > 5')" == "true" ]] \
  || fail "GPU temperature reads ${first_temp}C, at or below the 5C implausibility floor; the sensor is broken or frozen, and a broken sensor passes every cool gate"

distinct_temp_count() {
  printf '%s\n' "$@" | sort -u | wc -l | tr -d ' '
}

temps=("${first_temp}")
for _ in 1 2; do
  sleep 2
  temps+=("$(read_gpu_temp || true)")
done
if [[ "$(distinct_temp_count "${temps[@]}")" == "1" ]]; then
  for _ in 1 2 3; do
    sleep 5
    temps+=("$(read_gpu_temp || true)")
  done
  if [[ "$(distinct_temp_count "${temps[@]}")" == "1" ]]; then
    fail "the temperature reader at ${MLXFAST_MACMON} returned the identical value ${first_temp}C on ${#temps[@]} samples across ~20s; treating it as a frozen sensor, because a stuck reading passes every 50C cool gate on an arbitrarily hot GPU"
  fi
fi
ok "temperature reader is plausible and moving (samples: ${temps[*]})"

# --- 3. the timed pool is armed ---------------------------------------------
# "Armed" is a property of the CONTRACT, checked before anything on disk is
# looked at: a sentinel entry has no digest to verify a staged file against, so
# a staged file would be accepted on its name alone.
if grep -q 'PENDING-ORGANIZER' "${CONTRACT}"; then
  fail "the track contract still carries PENDING-ORGANIZER sentinels; the timed pool is unarmed and nothing can be pin-verified against it"
fi

pool_count="$(jq -r '.timed_prompt_pool | length' "${CONTRACT}")"
[[ "${pool_count}" =~ ^[1-9][0-9]*$ ]] || fail "timed_prompt_pool has ${pool_count} entries; it must hold at least one"
for field in sha256 r2_path; do
  [[ "$(jq -r --arg f "${field}" '[.timed_prompt_pool[][$f]] | unique | length' "${CONTRACT}")" == "${pool_count}" ]] \
    || fail "timed_prompt_pool has two entries with the same ${field}; pool entries must be distinct"
done

# A pin is {sha256, bytes} together; neither half alone is one. An entry that
# fails this is unarmed no matter what it is called.
malformed="$(jq -r '
  .timed_prompt_pool
  | to_entries
  | map(select(
      (.value.r2_path | type != "string" or length == 0)
      or (.value.sha256 | type != "string" or test("^[0-9a-f]{64}$") | not)
      or (.value.bytes | type != "number" or . <= 0)
    ))
  | map("timed_prompt_pool[" + (.key | tostring) + "]")
  | join(", ")
' "${CONTRACT}")"
[[ -z "${malformed}" ]] || fail "unarmed or malformed pool pin(s): ${malformed}"

hidden_sha="$(jq -r '.hidden_correctness_golden.sha256 // ""' "${CONTRACT}")"
hidden_bytes="$(jq -r '.hidden_correctness_golden.bytes // 0' "${CONTRACT}")"
printf '%s' "${hidden_sha}" | grep -Eq '^[0-9a-f]{64}$' \
  || fail "hidden_correctness_golden.sha256 is not a 64-hex digest; the token-fidelity oracle is unarmed"
printf '%s' "${hidden_bytes}" | grep -Eq '^[1-9][0-9]*$' \
  || fail "hidden_correctness_golden.bytes is not a positive integer"
ok "timed pool armed: ${pool_count} pinned tapes + a pinned hidden correctness golden"

# --- 4. the staged tapes match the pins -------------------------------------
GOLDEN_DIR="${MLXFAST_QWEN38_GOLDEN_DIR:-}"
[[ -n "${GOLDEN_DIR}" ]] \
  || fail "MLXFAST_QWEN38_GOLDEN_DIR is unset; the timed-pool tapes are staged onto the box out of band and this job holds no credential to fetch them"
[[ -d "${GOLDEN_DIR}" ]] \
  || fail "MLXFAST_QWEN38_GOLDEN_DIR does not exist or is not a directory: ${GOLDEN_DIR}"

verify_pin() {
  # verify_pin <path> <want_sha256> <want_bytes> <label>
  local path="$1" want_sha="$2" want_bytes="$3" label="$4" got_bytes got_sha
  [[ -f "${path}" ]] || fail "${label}: staged file is missing: ${path}"
  got_bytes="$(wc -c < "${path}" | tr -d '[:space:]')"
  [[ "${got_bytes}" == "${want_bytes}" ]] \
    || fail "${label}: byte-count mismatch (staged ${got_bytes}, pinned ${want_bytes}): ${path}"
  got_sha="$(shasum -a 256 "${path}" | awk '{print $1}')"
  [[ "${got_sha}" == "${want_sha}" ]] \
    || fail "${label}: sha256 mismatch (staged ${got_sha}, pinned ${want_sha}): ${path}"
}

expected_list=""
while IFS='	' read -r r2_path want_sha want_bytes; do
  [[ -n "${r2_path}" ]] || continue
  name="${r2_path##*/}"
  verify_pin "${GOLDEN_DIR}/${name}" "${want_sha}" "${want_bytes}" "timed-pool tape ${name}"
  expected_list="${expected_list}${name}
"
done <<EOF
$(jq -r '.timed_prompt_pool[] | [.r2_path, .sha256, (.bytes | tostring)] | @tsv' "${CONTRACT}")
EOF
ok "all ${pool_count} staged timed-pool tapes match their contract pins (bytes then sha256)"

# Per-depth oracles (organizer ruling 2026-09-07): every live_golden_speculative
# entry (one per depth and live golden) must be a well-formed pin AND staged, so
# a speculative submission never reaches the GPU to find its oracle missing.
# Absent map = serial-only track.
spec_malformed="$(jq -r '
  [ (.live_golden_speculative // {})
    | to_entries[] | .key as $depth
    | .value | to_entries[]
    | select(
        (.value.r2_path | type != "string" or length == 0)
        or (.value.sha256 | type != "string" or test("^[0-9a-f]{64}$") | not)
        or (.value.bytes | type != "number" or . <= 0)
      )
    | "live_golden_speculative[" + $depth + "][" + .key + "]" ]
  | join(", ")
' "${CONTRACT}")"
[[ -z "${spec_malformed}" ]] || fail "unarmed or malformed per-depth oracle pin(s): ${spec_malformed}"
spec_count=0
while IFS='	' read -r r2_path want_sha want_bytes; do
  [[ -n "${r2_path}" ]] || continue
  name="${r2_path##*/}"
  verify_pin "${GOLDEN_DIR}/${name}" "${want_sha}" "${want_bytes}" "per-depth oracle ${name}"
  # A per-depth oracle is a pinned cohort member: the staging-directory check
  # below must accept it beside the timed-pool tapes.
  if ! printf '%s' "${expected_list}" | grep -Fxq "${name}"; then
    expected_list="${expected_list}${name}
"
  fi
  spec_count=$((spec_count + 1))
done < <(jq -r '(.live_golden_speculative // {})[][] | [.r2_path, .sha256, (.bytes|tostring)] | @tsv' "${CONTRACT}")
ok "${spec_count} per-depth oracle(s) pinned and staged"

# A staged *.json whose sha256 and byte count equal the contract's
# digest-only hidden_correctness_golden pin is a pinned cohort member - the
# warm-up pin, byte-equal the first golden, installed beside the pool pins -
# not an extra. The contract gives the hidden golden no r2_path, so the match
# is by digest, never by name; everything else is still refused below.
hidden_sha=$(jq -r '.hidden_correctness_golden.sha256 // ""' "${CONTRACT}")
hidden_bytes=$(jq -r '.hidden_correctness_golden.bytes // 0' "${CONTRACT}")
hidden_staged_match=0
if [[ -n "${hidden_sha}" ]]; then
  while IFS= read -r staged_json; do
    [[ -f "${staged_json}" ]] || continue
    staged_sha=$(shasum -a 256 "${staged_json}" | awk '{print $1}')
    if [[ "${staged_sha}" == "${hidden_sha}" ]] \
      && [[ "$(wc -c < "${staged_json}" | tr -d '[:space:]')" == "${hidden_bytes}" ]]; then
      expected_list="${expected_list}${staged_json##*/}
"
      hidden_staged_match=1
    fi
  done < <(ls "${GOLDEN_DIR}"/*.json 2>/dev/null)
fi

warmup_sha=$(jq -r '.warmup_golden.sha256 // ""' "${CONTRACT}")
warmup_bytes=$(jq -r '.warmup_golden.bytes // 0' "${CONTRACT}")
warmup_staged_match=0
if [[ -n "${warmup_sha}" ]]; then
  while IFS= read -r staged_json; do
    [[ -f "${staged_json}" ]] || continue
    staged_sha=$(shasum -a 256 "${staged_json}" | awk '{print $1}')
    if [[ "${staged_sha}" == "${warmup_sha}" ]] \
      && [[ "$(wc -c < "${staged_json}" | tr -d '[:space:]')" == "${warmup_bytes}" ]]; then
      expected_list="${expected_list}${staged_json##*/}
"
      warmup_staged_match=1
    fi
  done < <(ls "${GOLDEN_DIR}"/*.json 2>/dev/null)
  [[ "${warmup_staged_match}" -eq 1 ]] \
    || fail "warmup_golden (sha256=${warmup_sha}, bytes=${warmup_bytes}) is not staged in ${GOLDEN_DIR}"
  ok "warmup_golden matches pinned sha256 and bytes"
fi

# The staging directory must hold the cohort and NOTHING ELSE.
# tools/qwen4-35b-a3b-measure-and-score.sh passes EVERY *.json in this directory as a
# --golden, so an extra file there is an extra cohort member -- it would change
# what is measured without failing anything downstream.
unexpected=""
for staged in "${GOLDEN_DIR}"/*.json; do
  [[ -e "${staged}" ]] || continue
  staged_name="${staged##*/}"
  if ! printf '%s' "${expected_list}" | grep -Fxq "${staged_name}"; then
    unexpected="${unexpected} ${staged_name}"
  fi
done
[[ -z "${unexpected}" ]] \
  || fail "MLXFAST_QWEN38_GOLDEN_DIR holds *.json file(s) that are not in the pinned cohort:${unexpected} (every *.json there is passed as a --golden, so an extra file silently changes the measured cohort)"
ok "no unpinned *.json in the staging directory"

# The hidden correctness oracle is pinned by digest only -- the contract gives
# it no r2_path -- and benchd resolves it itself. Require either an explicit
# MLXFAST_CORRECTNESS_GOLDEN_PATH pin match or a digest-verified staged copy in
# GOLDEN_DIR before any build or GPU work runs.
if [[ -n "${MLXFAST_CORRECTNESS_GOLDEN_PATH:-}" ]]; then
  verify_pin "${MLXFAST_CORRECTNESS_GOLDEN_PATH}" "${hidden_sha}" "${hidden_bytes}" "hidden correctness golden"
  ok "MLXFAST_CORRECTNESS_GOLDEN_PATH matches hidden_correctness_golden"
elif [[ -n "${hidden_sha}" ]]; then
  [[ "${hidden_staged_match}" -eq 1 ]] \
    || fail "hidden_correctness_golden (sha256=${hidden_sha}, bytes=${hidden_bytes}) is not staged in ${GOLDEN_DIR} and MLXFAST_CORRECTNESS_GOLDEN_PATH is unset"
  ok "hidden_correctness_golden digest-verified in ${GOLDEN_DIR}"
fi

# --- 4b. the live goldens the ranked run scores over are staged -------------
# The ranked run reads the fixture's live_goldens, each resolved by
# tools/qwen4-35b-a3b-measure-and-score.sh as <name>.golden.json. The loop above
# already pin-verified each one AS a pool member; this asserts that every name
# in live_goldens actually NAMES a pinned pool entry and is staged, so a list
# that points at a golden absent from the pool -- or a box that staged the pool
# but not a live golden -- is caught here, pre-GPU, rather than at measure
# time.
live_count=0
while IFS= read -r live_name; do
  live_golden_base="${live_name}.golden.json"
  printf '%s' "${expected_list}" | grep -Fxq "${live_golden_base}" \
    || fail "live golden '${live_name}' names no timed_prompt_pool entry (looked for ${live_golden_base}); it carries no pin and cannot be pin-verified"
  [[ -f "${GOLDEN_DIR}/${live_golden_base}" ]] \
    || fail "the live golden ${live_golden_base} is not staged in ${GOLDEN_DIR}; the ranked run scores over it"
  ok "live golden ${live_golden_base} is pinned and staged"
  live_count=$((live_count + 1))
done < <(jq -r '(.live_goldens // [])[]' "${CONTRACT}")
[[ "${live_count}" -gt 0 ]] \
  || fail "the fixture declares no live_goldens; there is no golden for the ranked run to score over"

# --- 5. the fixture is armed for official scoring ---------------------------
# benchd refuses, pre-GPU, to seal an official artifact unless the fixture
# declares official_scoring_enabled: true (enforce_official_scoring_enabled).
# false AND absent both refuse -- an absent arm state is not an armed one. The
# measure wrapper's --preflight-only mirrors this; refusing here makes an
# unarmed ranked dispatch fail before setup rather than after the GPU window.
armed="$(jq -r '.official_scoring_enabled // false' "${CONTRACT}")"
[[ "${armed}" == "true" ]] \
  || fail "the track contract does not declare official_scoring_enabled: true (got '${armed}'); benchd refuses to seal an official score for an unarmed track, and so does this gate"
ok "fixture is armed for official scoring (official_scoring_enabled: true)"

# --- 6. the paired legs: the reference workspace and this box's band --------
# THE RUN IS PAIRED, AND THE PAIR IS PER BOX (organizer ruling 2026-09-08). A ranked
# run measures TWO legs on the same box in the same job: a SERIAL-CONTROL leg on
# the organizer-staged reference tree and the CANDIDATE leg on the submission
# tree. The score is the LIVE ratio of the two. Nothing stores a pair.
#
# So two things must be true of this box before a window opens:
#
#   MLXFAST_BASELINE_WORKSPACE   a BUILT checkout of this repository at the
#                                fixture's baseline_reference_commit. The
#                                serial-control leg runs there. A tree at a
#                                different commit is a different denominator,
#                                so the HEAD check is exact, not a prefix.
#   MLXFAST_BASELINE_CALIBRATION this box's baseline-calibration.json: the
#                                HEALTH BAND leg 1 must land inside. It is
#                                NEVER the denominator. benchd kills the run by
#                                name when leg 1 falls outside the band, so a
#                                file naming another box or another reference
#                                commit would judge this leg against the wrong
#                                machine.
#
# Both are refused by NAME. There is no default and no fallback: a box that
# cannot present a verified reference tree measures nothing.
BASELINE_WORKSPACE="${MLXFAST_BASELINE_WORKSPACE:-}"
BASELINE_CALIBRATION="${MLXFAST_BASELINE_CALIBRATION:-}"

[[ -n "${BASELINE_WORKSPACE}" ]] \
  || fail "MLXFAST_BASELINE_WORKSPACE is unset; the paired run has no reference tree for the serial-control leg, so it has no denominator"
[[ -d "${BASELINE_WORKSPACE}" ]] \
  || fail "MLXFAST_BASELINE_WORKSPACE does not exist or is not a directory: ${BASELINE_WORKSPACE}"
[[ -n "${BASELINE_CALIBRATION}" ]] \
  || fail "MLXFAST_BASELINE_CALIBRATION is unset; the serial-control leg would have no health band and a box that was not itself would still seal a score"
[[ -f "${BASELINE_CALIBRATION}" ]] \
  || fail "MLXFAST_BASELINE_CALIBRATION does not name a file: ${BASELINE_CALIBRATION}"

REFERENCE_COMMIT="$(jq -r '.baseline_reference_commit // ""' "${CONTRACT}")"
printf '%s' "${REFERENCE_COMMIT}" | grep -Eq '^[0-9a-f]{40}$' \
  || fail "the track contract declares no 40-hex baseline_reference_commit (got '${REFERENCE_COMMIT}'); there is nothing to hold the reference tree to"

command -v git >/dev/null 2>&1 || fail "git is required to verify the reference workspace's HEAD"
[[ -e "${BASELINE_WORKSPACE}/.git" ]] \
  || fail "MLXFAST_BASELINE_WORKSPACE is not a git checkout (no .git at ${BASELINE_WORKSPACE}); its commit cannot be verified, so the serial-control leg would run on an unidentified tree"
workspace_head="$(git -c "safe.directory=${BASELINE_WORKSPACE}" -C "${BASELINE_WORKSPACE}" rev-parse HEAD 2>/dev/null || true)"
[[ "${workspace_head}" == "${REFERENCE_COMMIT}" ]] \
  || fail "the reference workspace is at '${workspace_head:-nothing}' but the contract pins baseline_reference_commit ${REFERENCE_COMMIT}; re-stage it with tools/stage-baseline-workspace.sh"
ok "reference workspace is a git checkout at baseline_reference_commit ${REFERENCE_COMMIT}"

# The reference tree must be BUILT, in the layout tools/stage-bench-worker.sh
# writes: benchd resolves the engine at the fixed workspace-relative path
# .build/release/bench-worker, and Metal loads mlx.metallib from the SAME
# directory as the running binary. The fingerprint sidecar travels with the
# metallib -- the harness reads it at <metallib>.fingerprint, and a metallib
# without one fails that check exactly as a tampered one does.
REFERENCE_WORKER="${BASELINE_WORKSPACE}/.build/release/bench-worker"
REFERENCE_METALLIB="${BASELINE_WORKSPACE}/.build/release/mlx.metallib"
[[ -x "${REFERENCE_WORKER}" ]] \
  || fail "the reference workspace has no executable worker at ${REFERENCE_WORKER}; build and stage it on the box (tools/stage-baseline-workspace.sh), because nothing in the ranked job builds it"
# Kernel-library gate (R9-F134 follow-up to R9-F126): Cmlx resolves Metal
# kernels co-located mlx.metallib FIRST, falling back to the bundle
# default.metallib when no sibling exists. Both are valid staged states, but
# they load DIFFERENT kernels, so whichever state is staged must be the one
# the pinned calibration measured - the tool asserts a loadable library, not
# which one. A sibling requires its fingerprint sidecar (a metallib without
# one fails the same way a tampered one does); no sibling requires the bundle
# default.metallib to exist (nothing to fall back to otherwise).
if [[ -f "${REFERENCE_METALLIB}" ]]; then
  [[ -f "${REFERENCE_METALLIB}.fingerprint" ]] \
    || fail "the reference metallib has no fingerprint sidecar at ${REFERENCE_METALLIB}.fingerprint; the harness reads it there, and a metallib without one fails the check the same way a tampered one does"
  ok "reference worker staged with its co-located mlx.metallib and fingerprint sidecar"
else
  BUNDLE_METALLIB="${BASELINE_WORKSPACE}/.build/out/Products/Release/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib"
  [[ -f "${BUNDLE_METALLIB}" ]] \
    || fail "the reference worker has no sibling mlx.metallib at ${REFERENCE_METALLIB} and no bundle fallback at ${BUNDLE_METALLIB}; with neither, Cmlx has no Metal kernel library and the serial-control leg dies at its first MLXArray"
  ok "reference worker staged WITHOUT a sibling metallib: Cmlx falls back to the bundle default.metallib (the R9-F126 proven-kernel state the pinned calibration measured)"
fi

# The control leg runs on the pinned commit END TO END, which includes the
# weights the reference tree's OWN transform produced. Sharing the candidate's
# transformed tree would put a submission's transform on both sides of the
# ratio, which is the one thing a control leg exists to prevent.
# Transformed-weights gate. Two valid states: the transform's config.json
# staged beside the shards, or the F126 layout - shards + SHA256SUMS with NO
# config.json, where the runtime authors its own pinned config at boot (the
# 6.4.2-toolchain tokenizer path rejects a hand-authored config.json, which is
# why it was quarantined). Either way the shards must be present and counted.
if [[ -f "${BASELINE_WORKSPACE}/weights/config.json" ]]; then
  ok "reference workspace carries its own transformed weights (config.json + shards)"
else
  shard_count="$(find "${BASELINE_WORKSPACE}/weights" -maxdepth 1 -name '*.safetensors' | wc -l | tr -d ' ')"
  [[ "${shard_count}" -gt 0 ]] \
    || fail "the reference workspace has no transformed weights at ${BASELINE_WORKSPACE}/weights (no config.json and no *.safetensors); tools/stage-baseline-workspace.sh runs the tree's own transform, and the control leg must not borrow the candidate's"
  [[ -f "${BASELINE_WORKSPACE}/weights/SHA256SUMS" ]] \
    || fail "the reference weights have no SHA256SUMS manifest at ${BASELINE_WORKSPACE}/weights/SHA256SUMS; unmanifested shards cannot be told apart from a partial staging"
  ok "reference workspace carries its own transformed weights (F126 layout: ${shard_count} shards + SHA256SUMS, runtime authors its own config)"
fi

# The commit's own date bounds the calibration from below: a calibration
# captured BEFORE the reference tree existed cannot have measured that tree.
reference_commit_date="$(git -c "safe.directory=${BASELINE_WORKSPACE}" -C "${BASELINE_WORKSPACE}" show -s --format=%cI "${REFERENCE_COMMIT}" 2>/dev/null || true)"
[[ -n "${reference_commit_date}" ]] \
  || fail "cannot read the commit date of ${REFERENCE_COMMIT} from ${BASELINE_WORKSPACE}; the calibration's captured_at cannot be bounded"

# The calibration file. python3 parses it (the fixture's own tools already
# require python3), checks every field the ranked path depends on, and prints
# ONE refusal naming the first thing that is wrong.
CALIBRATION_TRACK_ID="$(jq -r '.track_id' "${CONTRACT}")"
command -v python3 >/dev/null 2>&1 || fail "python3 is required to validate the baseline calibration file"
calibration_error="$(
  MLXFAST_CAL_PATH="${BASELINE_CALIBRATION}" \
  MLXFAST_CAL_TRACK_ID="${CALIBRATION_TRACK_ID}" \
  MLXFAST_CAL_REF_COMMIT="${REFERENCE_COMMIT}" \
  MLXFAST_CAL_REF_DATE="${reference_commit_date}" \
  MLXFAST_CAL_BOX="${RUNNER_NAME:-}" \
  MLXFAST_CAL_LIVE="$(jq -r '(.live_goldens // [])[]' "${CONTRACT}")" \
  python3 - <<'PYEOF'
import datetime
import json
import math
import os
import sys

path = os.environ["MLXFAST_CAL_PATH"]


def refuse(message):
    sys.stdout.write(message)
    raise SystemExit(0)


try:
    with open(path, encoding="utf-8") as handle:
        cal = json.load(handle)
except (OSError, json.JSONDecodeError) as exc:
    refuse(f"the baseline calibration file does not parse as JSON ({exc}): {path}")

if not isinstance(cal, dict):
    refuse(f"the baseline calibration file is not a JSON object: {path}")

# Version 3 holds one entry for each prompt in `prompts`, and its decode mean is
# the DECODE WINDOW per token: decode-run time / N, with no seed prefill in it
# (benchd ecd66fe, organizer ruling 2026-10-07). Versions 1 and 2 recorded the whole window
# (seed prefill plus decode, over N) as decode, so their band does not describe
# the control leg benchd measures now.
version = cal.get("version")
if version in (1, 2):
    refuse(
        f"baseline calibration version is {version!r}: it recorded decode as the whole "
        "window (seed prefill plus decode, over N), and decode is now the decode window "
        "only (decode-run time / N). Recalibrate this box with tools/calibrate-box.sh and "
        "a benchd at or after ecd66fe, which writes version 3"
    )
if version != 3:
    refuse(
        f"baseline calibration version is {version!r}, expected 3; "
        "this box's file was written by a different calibrator"
    )
entries = cal.get("prompts")
if not isinstance(entries, list) or not entries or not all(
    isinstance(entry, dict) for entry in entries
):
    refuse("baseline calibration prompts is not a list of one entry for each prompt")

held = [entry.get("prompt") for entry in entries]
for live in os.environ["MLXFAST_CAL_LIVE"].split():
    if live not in held:
        refuse(
            f"baseline calibration has no entry for live prompt {live!r}; it holds "
            f"{held!r}, so the control leg on {live!r} would have no health band"
        )

want_track = os.environ["MLXFAST_CAL_TRACK_ID"]
if cal.get("track_id") != want_track:
    refuse(
        f"baseline calibration track_id is {cal.get('track_id')!r} but this track is "
        f"{want_track!r}; the band belongs to another track"
    )

want_box = os.environ["MLXFAST_CAL_BOX"]
if want_box:
    if cal.get("box") != want_box:
        refuse(
            f"baseline calibration box is {cal.get('box')!r} but this runner is "
            f"{want_box!r}; the band was measured on another machine and says nothing "
            "about this one"
        )

want_commit = os.environ["MLXFAST_CAL_REF_COMMIT"]
if cal.get("reference_commit") != want_commit:
    refuse(
        f"baseline calibration reference_commit is {cal.get('reference_commit')!r} but "
        f"the contract pins {want_commit!r}; the band measured a different reference tree"
    )

numeric_fields = (
    "passes",
    "prefill_seconds_per_token_mean",
    "decode_seconds_per_token_mean",
    "prefill_cv",
    "decode_cv",
    "prefill_band_low",
    "prefill_band_high",
    "decode_band_low",
    "decode_band_high",
)
for entry in entries:
    for field in numeric_fields:
        value = entry.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            refuse(f"baseline calibration {field} is {value!r}, which is not a number")
        if not math.isfinite(value):
            refuse(f"baseline calibration {field} is {value!r}, which is not finite")
        if value <= 0:
            refuse(
                f"baseline calibration {field} is {value!r}; every measured value and every "
                "band edge must be positive (a zero CV across repeated passes is a frozen "
                "clock, not a stable box)"
            )

    for axis in ("prefill", "decode"):
        low = entry[f"{axis}_band_low"]
        high = entry[f"{axis}_band_high"]
        if not low < 1 < high:
            refuse(
                f"baseline calibration {axis} band is [{low}, {high}]; a band must straddle "
                "1 (low < 1 < high), or the leg it judges can never be healthy"
            )

captured_at = cal.get("captured_at")
if not isinstance(captured_at, str) or not captured_at:
    refuse(f"baseline calibration captured_at is {captured_at!r}, expected an RFC 3339 timestamp")
try:
    captured = datetime.datetime.fromisoformat(captured_at.replace("Z", "+00:00"))
except ValueError:
    refuse(f"baseline calibration captured_at {captured_at!r} is not an RFC 3339 timestamp")
if captured.tzinfo is None:
    refuse(f"baseline calibration captured_at {captured_at!r} carries no timezone offset")
reference_date = datetime.datetime.fromisoformat(os.environ["MLXFAST_CAL_REF_DATE"])
if captured <= reference_date:
    refuse(
        f"baseline calibration captured_at {captured_at} is not after the reference "
        f"commit's date {reference_date.isoformat()}; it cannot have measured a tree "
        "that did not exist yet"
    )
PYEOF
)" || fail "the baseline calibration validator failed to run against ${BASELINE_CALIBRATION}"
[[ -z "${calibration_error}" ]] || fail "${calibration_error} (${BASELINE_CALIBRATION})"
if [[ -n "${RUNNER_NAME:-}" ]]; then
  ok "baseline calibration parses and names this track, this box (${RUNNER_NAME}) and the reference commit"
else
  ok "baseline calibration parses and names this track and the reference commit (RUNNER_NAME unset, so the box name is not checked)"
fi

# --- 7. the job account boundary (official runs only) ------------------------
# GHSA-rc55-jfmg-gvc9 and GHSA-2j7x-cjrv-43wv. A ranked job runs participant
# code as the job account. The box converge makes that account an
# unprivileged account that can read the evaluator material but cannot change
# it. This section refuses the run when the box is not in that state, before
# any participant code runs and before anything loads.
#
# The checks run on an official run only: a self-hosted Actions runner
# (RUNNER_ENVIRONMENT=self-hosted) or MLXFAST_OFFICIAL_BENCHMARK_RUN=1. A hand
# run by the operator owns these paths by design, and is not checked.
#
#   7a. The job account does not own, and cannot write, the evaluator material:
#       the goldens, the correctness golden, benchd-bin, the reference
#       workspace, the calibration file, the reference checkpoint, the
#       temperature reader and the metallib stage. The check is exhaustive:
#       one python3 walk looks at every item in each tree and at every
#       directory above each path up to /, because a writable directory above
#       a path lets the job replace the path. Ownership is read from lstat.
#       Write access is a real access test (os.access W_OK), so it applies the
#       mode and the ACL. A writable sticky directory above a path (/tmp) is
#       accepted only when neither it nor the next item on the path belongs to
#       the job account. The pass line gives the counts.
#   7b. The job account has no privilege: its uid is not 0, it is not in the
#       admin, wheel or sudo group, and `sudo -n true` fails. 7b runs before
#       7a, because a root account owns every directory above every path and
#       its 7a refusal would not name the real fault.
official_run=0
if [[ "${RUNNER_ENVIRONMENT:-}" == "self-hosted" || "${MLXFAST_OFFICIAL_BENCHMARK_RUN:-0}" == "1" ]]; then
  official_run=1
fi

# boundary_refuse <check> <message>
boundary_refuse() {
  fail "account boundary check $1: $2"
}

# require_not_job_writable <label> <path> [<label> <path>]...: one walk over
# every protected tree. For every item in each tree (the path itself, every
# directory, file and symlink under it) the job account must not own it and a
# real access test (os.access W_OK, which applies the mode AND the ACL) must
# say the job account cannot write it. For every directory above each path, up
# to /, on the path as given and on its resolved path, the job account must not
# own it and must not be able to write it. One exception: a writable directory
# with the sticky bit (/tmp) is accepted when neither it nor the next item on
# the path belongs to the job account, because then the job cannot rename or
# remove that item.
require_not_job_writable() {
  local result
  result="$(python3 - "${JOB_UID}" "$@" <<'PYEOF'
import os
import stat
import sys

uid = int(sys.argv[1])
pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))


def refuse(message):
    print(message)
    sys.exit(1)


def walk_error(error):
    refuse("cannot list %s (%s); every item under it must be checked" % (error.filename, error.strerror))


entry_count = 0
checked_ancestors = set()


def check_entry(path, label):
    global entry_count
    entry_count += 1
    if os.lstat(path).st_uid == uid:
        refuse("the job account (uid %d) owns %s, which is part of %s. The operator account must own it. Run the box converge." % (uid, path, label))
    if os.access(path, os.W_OK):
        refuse("the job account can write %s, which is part of %s. Run the box converge." % (path, label))


def check_ancestors(path, label, top):
    child = path
    parent = os.path.dirname(child)
    while True:
        if (parent, child) not in checked_ancestors:
            checked_ancestors.add((parent, child))
            info = os.stat(parent)
            if info.st_uid == uid:
                refuse("the job account (uid %d) owns %s, a directory above %s (%s), so it can replace %s. Run the box converge." % (uid, parent, label, top, top))
            if os.access(parent, os.W_OK):
                sticky = info.st_mode & stat.S_ISVTX
                if not (sticky and os.lstat(child).st_uid != uid):
                    refuse("the job account can write %s, a directory above %s (%s), so it can replace %s. Run the box converge." % (parent, label, top, top))
        if parent == "/":
            break
        child, parent = parent, os.path.dirname(parent)


for label, path in pairs:
    if not os.path.lexists(path):
        refuse("%s does not exist at %s" % (label, path))
    check_entry(path, label)
    if os.path.isdir(path):
        for root, dirs, files in os.walk(path, onerror=walk_error):
            for name in dirs + files:
                check_entry(os.path.join(root, name), label)
    lexical = os.path.abspath(path)
    check_ancestors(lexical, label, path)
    resolved = os.path.realpath(path)
    if resolved != lexical:
        check_ancestors(resolved, label, path)

directories = len({parent for parent, _ in checked_ancestors})
print("checked %d items in %d protected trees (owner, and write access by mode and ACL) and %d directories above them up to /" % (entry_count, len(pairs), directories))
PYEOF
)" || boundary_refuse 7a "${result}"
  printf '%s' "${result}"
}

if [[ "${official_run}" == "1" ]]; then
  JOB_UID="$(id -u)"
  [[ "${JOB_UID}" =~ ^[0-9]+$ ]] || boundary_refuse 7b "cannot read the uid of the job account"

  # 7b
  [[ "${JOB_UID}" != "0" ]] || boundary_refuse 7b "the job runs as root (uid 0); it must run as the unprivileged runner account"
  for group in $(id -Gn); do
    case "${group}" in
      admin|wheel|sudo)
        boundary_refuse 7b "the job account is in the ${group} group; it must have no privilege" ;;
    esac
  done
  if command -v sudo >/dev/null 2>&1 && sudo -n true </dev/null >/dev/null 2>&1; then
    boundary_refuse 7b "sudo -n true succeeds for the job account; it must have no privilege"
  fi
  ok "account boundary 7b: the job account is not root, not in admin, wheel or sudo, and has no sudo"

  # 7a
  for var in BENCHD_BIN_DIR MLXFAST_REFERENCE_DIR; do
    eval "value=\${${var}:-}"
    [[ -n "${value}" ]] || boundary_refuse 7a "${var} is not set; an official run needs the runner environment to name it"
  done
  protected=(
    "the golden directory (MLXFAST_QWEN38_GOLDEN_DIR)" "${GOLDEN_DIR}"
    "benchd-bin (BENCHD_BIN_DIR)" "${BENCHD_BIN_DIR}"
    "the reference workspace (MLXFAST_BASELINE_WORKSPACE)" "${BASELINE_WORKSPACE}"
    "the calibration file (MLXFAST_BASELINE_CALIBRATION)" "${BASELINE_CALIBRATION}"
    "the reference checkpoint (MLXFAST_REFERENCE_DIR)" "${MLXFAST_REFERENCE_DIR}"
    "the temperature reader (MLXFAST_MACMON)" "${MLXFAST_MACMON}"
  )
  if [[ -n "${MLXFAST_CORRECTNESS_GOLDEN_PATH:-}" ]]; then
    protected+=("the correctness golden (MLXFAST_CORRECTNESS_GOLDEN_PATH)" "${MLXFAST_CORRECTNESS_GOLDEN_PATH}")
  fi
  if [[ -n "${MLXFAST_METALLIB_STAGE:-}" ]]; then
    protected+=("the metallib stage (MLXFAST_METALLIB_STAGE)" "${MLXFAST_METALLIB_STAGE}")
  fi
  walk_summary="$(require_not_job_writable "${protected[@]}")" || exit 1
  ok "account boundary 7a: the job account (uid ${JOB_UID}) owns none of the evaluator material and cannot write it: ${walk_summary}"
else
  ok "account boundary not checked: this is not an official run (RUNNER_ENVIRONMENT is not self-hosted and MLXFAST_OFFICIAL_BENCHMARK_RUN is not 1)"
fi

echo "ranked-box-preflight: all checks passed"
