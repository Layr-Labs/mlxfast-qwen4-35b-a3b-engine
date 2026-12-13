#!/usr/bin/env bash
# Unit test for tools/spec-declaration.sh on track qwen4-35b-a3b-mlx-v1.
# Offline, no GPU, no serve -- drives the trusted declaration->serve-spec
# deriver against the real contract fixture with throwaway manifests, verifying:
#   - checked-in default manifest on main is serial (enabled: false, depth 0),
#   - toggling enabled: true + num_speculative_tokens: 3 yields mtp3 cleanly,
#   - SPEC_MAX_TOKENS=3 (depths 1..3 allowed; depth 4+ refused, fail-closed),
#   - pinned-only source enforcement (remote, in_branch, r2:/hf: source_url,
#     in-branch path, mismatched sha256, and mismatched on-disk embedded mtp.*
#     provenance are all refused).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
DECL="${SCRIPT_DIR}/tools/spec-declaration.sh"
CONTRACT="${SCRIPT_DIR}/fixtures/qwen4_35b_a3b_mlx_v1_track.json"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

fails=0
mani=0

manifest() {
  mani=$((mani + 1))
  local path="${WORK}/manifest-${mani}.json"
  printf '%s' "$1" > "${path}"
  printf '%s' "${path}"
}

expect_ok() {
  local label="$1" json="$2" sub="$3" want="$4" got rc
  got="$(SPEC_DECLARATION_MANIFEST="$(manifest "${json}")" SPEC_DECLARATION_CONTRACT="${CONTRACT}" \
    "${DECL}" "${sub}" 2>/dev/null)"
  rc=$?
  if [[ ${rc} -eq 0 && "${got}" == "${want}" ]]; then
    echo "PASS ${label} (${sub} => ${got})"
  else
    echo "FAIL ${label}: ${sub} rc=${rc} got='${got}' want rc=0 '${want}'"
    fails=$((fails + 1))
  fi
}

expect_refuse() {
  local label="$1" json="$2" needle="$3" err rc
  err="$(SPEC_DECLARATION_MANIFEST="$(manifest "${json}")" SPEC_DECLARATION_CONTRACT="${CONTRACT}" \
    "${DECL}" draft-len 2>&1 >/dev/null)"
  rc=$?
  if [[ ${rc} -ne 0 && "${err}" == *"${needle}"* ]]; then
    echo "PASS ${label} (refused: ${err##*REFUSING -- })"
  else
    echo "FAIL ${label}: expected refusal containing '${needle}', got rc=${rc} err='${err}'"
    fails=$((fails + 1))
  fi
}

# --- the contract this test pins --------------------------------------------
permitted="$(jq -c '.mtp_head.permitted_draft_depths' "${CONTRACT}")"
if [[ "${permitted}" != "[1,2,3]" ]]; then
  echo "FAIL contract envelope: mtp_head.permitted_draft_depths is ${permitted}, expected [1,2,3]"
  fails=$((fails + 1))
fi
if [[ "$(jq -r '.mtp_head.decoder // ""' "${CONTRACT}")" != "mtp" ]]; then
  echo "FAIL contract envelope: mtp_head.decoder is not \"mtp\""
  fails=$((fails + 1))
fi
if [[ "$(jq -r '.mtp_head.embedded // false' "${CONTRACT}")" != "true" ]]; then
  echo "FAIL contract envelope: mtp_head.embedded is not true"
  fails=$((fails + 1))
fi

# --- checked-in default manifest on main (serial baseline: enabled=false, depth 0) ---
for pair in "decoder:mtp" "speculative:0" "draft-len:0" "describe:serial"; do
  sub="${pair%%:*}"
  want="${pair#*:}"
  got="$("${DECL}" "${sub}" 2>/dev/null)"
  rc=$?
  if [[ ${rc} -eq 0 && "${got}" == "${want}" ]]; then
    echo "PASS checked-in-manifest-${sub} (${sub} => ${got})"
  else
    echo "FAIL checked-in-manifest-${sub}: rc=${rc} got='${got}' want rc=0 '${want}'"
    fails=$((fails + 1))
  fi
done

# Flipping .spec.enabled=true + .spec.num_speculative_tokens=3 yields mtp3 cleanly
toggled="${WORK}/manifest-toggled-mtp3.json"
jq '.spec.enabled = true | .spec.num_speculative_tokens = 3' "${SCRIPT_DIR}/mtp-head.manifest.json" > "${toggled}"
got="$(SPEC_DECLARATION_MANIFEST="${toggled}" SPEC_DECLARATION_CONTRACT="${CONTRACT}" "${DECL}" describe 2>/dev/null)"
if [[ "${got}" == "mtp3" ]]; then
  echo "PASS checked-in-manifest-toggle-enabled-true (describe => mtp3)"
else
  echo "FAIL checked-in-manifest-toggle-enabled-true: got '${got}', want 'mtp3'"
  fails=$((fails + 1))
fi

# --- serial (the no-op) -----------------------------------------------------
expect_ok  "absent-spec-is-serial"        '{}' describe serial
expect_ok  "disabled-is-serial"           '{"spec":{"enabled":false,"num_speculative_tokens":0}}' describe serial
expect_ok  "disabled-depth3-is-serial"    '{"spec":{"enabled":false,"num_speculative_tokens":3}}' describe serial
expect_ok  "enabled-zero-is-serial"       '{"spec":{"enabled":true,"num_speculative_tokens":0}}'  describe serial

# --- decoder defaults to mtp; non-mtp decoders refused ----------------------
expect_ok  "absent-decoder-is-mtp"        '{}' decoder mtp
expect_ok  "explicit-mtp-decoder"         '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":3}}' decoder   mtp
expect_ok  "explicit-mtp-describe"        '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":3}}' describe  mtp3
expect_refuse "dflash-decoder-refused"    '{"spec":{"decoder":"dflash","enabled":true,"num_speculative_tokens":3}}' "this track declares mtp only"
expect_refuse "unknown-decoder-refused"   '{"spec":{"decoder":"eagle","enabled":true,"num_speculative_tokens":2}}' "this track declares mtp only"

# --- the three permitted depths on the mtp slot name ------------------------
expect_ok  "mtp1-permitted"   '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":1}}' describe    mtp1
expect_ok  "mtp1-draftlen"    '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":1}}' draft-len   1
expect_ok  "mtp2-permitted"   '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' describe    mtp2
expect_ok  "mtp2-draftlen"    '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' draft-len   2
expect_ok  "mtp3-permitted"   '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":3}}' describe    mtp3
expect_ok  "mtp3-speculative" '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":3}}' speculative 1

# --- the restriction: depths ABOVE 3 are refused (SPEC_MAX_TOKENS=3) --------
expect_refuse "mtp4-refused"  '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":4}}' "outside the permitted range 0..3"
expect_refuse "mtp8-refused"  '{"spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":8}}' "outside the permitted range 0..3"

# --- fail-closed when contract omits permitted_draft_depths -----------------
bad_contract="${WORK}/contract-missing-depths.json"
jq 'del(.mtp_head.permitted_draft_depths)' "${CONTRACT}" > "${bad_contract}"
err="$(SPEC_DECLARATION_MANIFEST="${toggled}" SPEC_DECLARATION_CONTRACT="${bad_contract}" "${DECL}" draft-len 2>&1 >/dev/null)"
rc=$?
if [[ ${rc} -ne 0 && "${err}" == *"failing closed"* ]]; then
  echo "PASS missing-contract-depths-fails-closed"
else
  echo "FAIL missing-contract-depths-fails-closed: rc=${rc} err='${err}'"
  fails=$((fails + 1))
fi

# --- pinned-only provenance & SHA-256 enforcement ---------------------------
expect_refuse "source-remote-refused" \
  '{"source":"remote","source_url":"r2:evil/mtp.safetensors","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' \
  "source='remote' is refused"
expect_refuse "source-in-branch-refused" \
  '{"source":"in_branch","path":"weights/evil.safetensors","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' \
  "source='in_branch' is refused"
expect_refuse "pinned-with-r2-url-refused" \
  '{"source":"pinned","source_url":"r2:bucket/head.safetensors","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' \
  "external or r2: MTP head fetches are forbidden"
expect_refuse "pinned-with-path-refused" \
  '{"source":"pinned","path":"custom/mtp.safetensors","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' \
  "in-branch MTP head paths are forbidden"
expect_refuse "mismatched-sha256-refused" \
  '{"source":"pinned","sha256":"0000000000000000000000000000000000000000000000000000000000000000","spec":{"decoder":"mtp","enabled":true,"num_speculative_tokens":2}}' \
  "does not match contract pinned mtp_head.sha256"

# On-disk validate --weights refuses tampered embedded shard and accepts matching provenance
mock_weights="${WORK}/mock-weights"
mkdir -p "${mock_weights}"
printf 'fake-shard-3-bytes' > "${mock_weights}/model-00003-of-00007.safetensors"
printf 'fake-shard-7-bytes' > "${mock_weights}/model-00007-of-00007.safetensors"
cat > "${mock_weights}/model.safetensors.index.json" <<'JSON'
{
  "weight_map": {
    "language_model.model.embed_tokens.weight": "model-00001-of-00007.safetensors",
    "mtp.fc.weight": "model-00003-of-00007.safetensors",
    "mtp.norm.weight": "model-00007-of-00007.safetensors"
  }
}
JSON
mock_prov="$(python3 - "${mock_weights}" <<'PY'
import hashlib, json, os, sys
d = sys.argv[1]
h = hashlib.sha256()
total = 0
for s in ("model-00003-of-00007.safetensors", "model-00007-of-00007.safetensors"):
    b = open(os.path.join(d, s), "rb").read()
    h.update(b)
    total += len(b)
h.update(b"mtp.fc.weight\tmodel-00003-of-00007.safetensors\n")
h.update(b"mtp.norm.weight\tmodel-00007-of-00007.safetensors\n")
print(f"{h.hexdigest()} {total}")
PY
)"
mock_sha="${mock_prov%% *}"
mock_bytes="${mock_prov##* }"
mock_contract="${WORK}/mock-contract.json"
jq --arg sha "${mock_sha}" --argjson bytes "${mock_bytes}" \
  '.mtp_head.sha256 = $sha | .mtp_head.bytes = $bytes | .mtp_head.embedded = true' "${CONTRACT}" > "${mock_contract}"
mock_manifest="$(manifest "{\"source\":\"pinned\",\"embedded\":true,\"sha256\":\"${mock_sha}\",\"spec\":{\"decoder\":\"mtp\",\"enabled\":true,\"num_speculative_tokens\":3}}")"
if SPEC_DECLARATION_MANIFEST="${mock_manifest}" SPEC_DECLARATION_CONTRACT="${mock_contract}" \
  "${DECL}" validate --weights "${mock_weights}" >/dev/null 2>&1; then
  echo "PASS validate-weights-accepts-matching-embedded-provenance"
else
  echo "FAIL validate-weights-accepts-matching-embedded-provenance"
  fails=$((fails + 1))
fi
empty_weights="${WORK}/empty-weights"
mkdir -p "${empty_weights}"
serial_manifest="$(manifest "{\"source\":\"pinned\",\"embedded\":true,\"sha256\":\"${mock_sha}\",\"spec\":{\"decoder\":\"mtp\",\"enabled\":false,\"num_speculative_tokens\":0}}")"
if SPEC_DECLARATION_MANIFEST="${serial_manifest}" SPEC_DECLARATION_CONTRACT="${mock_contract}" \
  "${DECL}" validate --weights "${empty_weights}" >/dev/null 2>&1; then
  echo "FAIL validate-weights-refuses-missing-index-even-in-serial-mode"
  fails=$((fails + 1))
else
  echo "PASS validate-weights-refuses-missing-index-even-in-serial-mode"
fi
if SPEC_DECLARATION_MANIFEST="${serial_manifest}" SPEC_DECLARATION_CONTRACT="${mock_contract}" \
  "${DECL}" validate --weights "" >/dev/null 2>&1; then
  echo "FAIL validate-weights-refuses-empty-weights-flag"
  fails=$((fails + 1))
else
  echo "PASS validate-weights-refuses-empty-weights-flag"
fi

printf 'tampered-shard-3!!' > "${mock_weights}/model-00003-of-00007.safetensors"
err="$(SPEC_DECLARATION_MANIFEST="${mock_manifest}" SPEC_DECLARATION_CONTRACT="${mock_contract}" \
  "${DECL}" validate --weights "${mock_weights}" 2>&1 >/dev/null)"
rc=$?
if [[ ${rc} -ne 0 && "${err}" == *"does not match pinned mtp_head.sha256"* ]]; then
  echo "PASS validate-weights-refuses-tampered-embedded-mtp-sha256"
else
  echo "FAIL validate-weights-refuses-tampered-embedded-mtp-sha256: rc=${rc} err='${err}'"
  fails=$((fails + 1))
fi

# --- malformed declarations refuse ------------------------------------------
expect_refuse "negative-refused"    '{"spec":{"enabled":true,"num_speculative_tokens":-1}}' "outside the permitted range 0..3"
expect_refuse "non-integer-refused" '{"spec":{"enabled":true,"num_speculative_tokens":1.5}}' "must be an integer"
expect_refuse "unknown-key-refused" '{"spec":{"enabled":true,"num_speculative_tokens":1,"foo":1}}' "unknown key"
expect_refuse "bad-enabled-refused" '{"spec":{"enabled":"yes","num_speculative_tokens":1}}' "must be a boolean"
expect_refuse "bad-decoder-refused" '{"spec":{"decoder":"dflash","enabled":true,"num_speculative_tokens":1}}' "is not a declarable decoder"
expect_refuse "bad-decoder-type-refused" '{"spec":{"decoder":3,"enabled":true,"num_speculative_tokens":1}}' "spec.decoder must be a string"

if [[ ${fails} -eq 0 ]]; then
  echo "OK: all spec-declaration envelope cases passed"
  exit 0
fi
echo "FAILED: ${fails} case(s)"
exit 1
