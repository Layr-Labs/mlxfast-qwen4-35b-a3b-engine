#!/usr/bin/env bash
#
# spec-declaration.sh -- the SINGLE trusted source that reads the participant's
# speculative-decode DECLARATION (`mtp-head.manifest.json`), enforces pinned-only
# embedded MTP head provenance + digest pinning, and derives the decoder and draft
# depth the ranked run requests from it.
#
# NOT AN EDITABLE PATH. The DECLARATION (mtp-head.manifest.json) is editable --
# a submission EXPRESSES a value there -- but this DERIVATION is trusted, so a
# submission cannot rewrite how the value is interpreted or relax the envelope.
#
# DECLARATION SHAPE (mtp-head.manifest.json):
#   "source": "pinned"   (the ONLY accepted source; "remote", "in_branch",
#                         r2:/hf: URLs, and non-empty source_url/path are refused)
#   "embedded": true     (Qwen 4 carries its 76 mtp.* tensors embedded inside
#                         pinned shards 3, 4, 7 of oQ4e-mtp@1818a053)
#   "sha256": "<64-hex>" (when present, must match the contract's mtp_head.sha256)
#   "spec": { "decoder": "mtp", "enabled": true|false, "num_speculative_tokens": 0..3 }
#
# VERBS
#   speculative            prints 1 when a depth is requested, else 0
#   decoder                prints the declared decoder ("mtp")
#   draft-len              prints the requested depth (0 when serial)
#   describe               prints "serial" or "mtpN"
#   validate [--weights D] exits 0 when declaration is well-formed, pinned-only,
#                          in-envelope, and (when --weights D is given) the staged
#                          embedded mtp.* provenance (or standalone file when
#                          embedded==false) matches the pinned bytes+sha256
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
MANIFEST="${SPEC_DECLARATION_MANIFEST:-${REPO_ROOT}/mtp-head.manifest.json}"
CONTRACT="${SPEC_DECLARATION_CONTRACT:-${REPO_ROOT}/fixtures/qwen4_35b_a3b_mlx_v1_track.json}"

fail() {
  echo "spec-declaration.sh: REFUSING -- $*" >&2
  exit 1
}

command -v jq >/dev/null 2>&1 || fail "jq is required to read the declaration"

# --- read contract pins (fail-closed) ---------------------------------------
[[ -f "${CONTRACT}" ]] || fail "track contract missing at ${CONTRACT}"
jq -e . >/dev/null 2>&1 < "${CONTRACT}" || fail "track contract at ${CONTRACT} is not valid JSON"

CONTRACT_SHA256="$(jq -r '.mtp_head.sha256 // empty' "${CONTRACT}" | tr '[:upper:]' '[:lower:]')"
CONTRACT_BYTES="$(jq -r '.mtp_head.bytes // empty' "${CONTRACT}")"
CONTRACT_FILE="$(jq -r '.mtp_head.file // empty' "${CONTRACT}")"
CONTRACT_EMBEDDED="$(jq -r 'if (.mtp_head | has("embedded")) then (.mtp_head.embedded | tostring) elif ((.mtp_head.file // "") == "") then "true" else "false" end' "${CONTRACT}")"
CONTRACT_MAX_BYTES=16106127360

# --- read the declaration ---------------------------------------------------
# An absent manifest OR an absent `spec` block is SERIAL: the pure no-op.
decoder="mtp"
enabled="false"
raw_tokens="0"
source_kind="pinned"
declared_sha256=""
declared_file="${CONTRACT_FILE}"
declared_max_bytes="${CONTRACT_MAX_BYTES}"
declared_bytes="0"

if [[ -f "${MANIFEST}" ]]; then
  jq -e . >/dev/null 2>&1 < "${MANIFEST}" || fail "mtp-head.manifest.json is not valid JSON"
  [[ "$(jq -r 'type' "${MANIFEST}")" == "object" ]] \
    || fail "mtp-head.manifest.json must be a JSON object"

  # Source enforcement: pinned ONLY. Refuse remote / in_branch / r2: / hf: / path.
  if [[ "$(jq -r 'has("source")' "${MANIFEST}")" == "true" ]]; then
    [[ "$(jq -r '.source | type' "${MANIFEST}")" == "string" ]] \
      || fail "source must be a string"
    source_kind="$(jq -r '.source' "${MANIFEST}")"
  fi
  case "${source_kind}" in
    pinned) ;;
    remote)
      fail "source='remote' is refused; this track accepts source 'pinned' only (embedded Qwen 4 MTP tensors)"
      ;;
    in_branch)
      fail "source='in_branch' is refused; this track accepts source 'pinned' only (embedded Qwen 4 MTP tensors)"
      ;;
    *)
      fail "source='${source_kind}' is refused; this track accepts source 'pinned' only"
      ;;
  esac

  if [[ "$(jq -r 'has("source_url") and .source_url != null and .source_url != ""' "${MANIFEST}")" == "true" ]]; then
    bad_url="$(jq -r '.source_url' "${MANIFEST}")"
    fail "source_url='${bad_url}' is refused; external or r2: MTP head fetches are forbidden on this track"
  fi
  if [[ "$(jq -r 'has("path") and .path != null and .path != ""' "${MANIFEST}")" == "true" ]]; then
    bad_path="$(jq -r '.path' "${MANIFEST}")"
    fail "path='${bad_path}' is refused; in-branch MTP head paths are forbidden on this track"
  fi

  if [[ "$(jq -r 'has("file") and .file != null and .file != ""' "${MANIFEST}")" == "true" ]]; then
    [[ "$(jq -r '.file | type' "${MANIFEST}")" == "string" ]] \
      || fail "file must be a string"
    declared_file="$(jq -r '.file' "${MANIFEST}")"
    if [[ -n "${CONTRACT_FILE}" && "${declared_file}" != "${CONTRACT_FILE}" ]]; then
      fail "file='${declared_file}' does not match pinned contract file '${CONTRACT_FILE}'"
    fi
  fi

  if [[ "$(jq -r 'has("max_bytes") and .max_bytes != null' "${MANIFEST}")" == "true" ]]; then
    [[ "$(jq -r '.max_bytes | type' "${MANIFEST}")" == "number" ]] \
      || fail "max_bytes must be a positive integer"
    declared_max_bytes="$(jq -r '.max_bytes' "${MANIFEST}")"
    printf '%s' "${declared_max_bytes}" | grep -Eq '^[1-9][0-9]*$' \
      || fail "max_bytes must be a positive integer (got '${declared_max_bytes}')"
    if (( declared_max_bytes > CONTRACT_MAX_BYTES )); then
      fail "max_bytes=${declared_max_bytes} exceeds track cap ${CONTRACT_MAX_BYTES}"
    fi
  fi

  if [[ "$(jq -r 'has("bytes") and .bytes != null' "${MANIFEST}")" == "true" ]]; then
    [[ "$(jq -r '.bytes | type' "${MANIFEST}")" == "number" ]] \
      || fail "bytes must be a non-negative integer"
    declared_bytes="$(jq -r '.bytes' "${MANIFEST}")"
    printf '%s' "${declared_bytes}" | grep -Eq '^[0-9]+$' \
      || fail "bytes must be a non-negative integer (got '${declared_bytes}')"
    if (( declared_bytes > declared_max_bytes )); then
      fail "bytes=${declared_bytes} exceeds max_bytes=${declared_max_bytes}"
    fi
  fi

  if [[ "$(jq -r 'has("sha256") and .sha256 != null and .sha256 != ""' "${MANIFEST}")" == "true" ]]; then
    [[ "$(jq -r '.sha256 | type' "${MANIFEST}")" == "string" ]] \
      || fail "sha256 must be a 64-char hex string"
    declared_sha256="$(jq -r '.sha256' "${MANIFEST}" | tr '[:upper:]' '[:lower:]')"
    printf '%s' "${declared_sha256}" | grep -Eq '^[0-9a-f]{64}$' \
      || fail "sha256='${declared_sha256}' is not a valid 64-hex SHA-256 digest"
    if [[ -n "${CONTRACT_SHA256}" && "${declared_sha256}" != "${CONTRACT_SHA256}" ]]; then
      fail "declared sha256 '${declared_sha256}' does not match contract pinned mtp_head.sha256 '${CONTRACT_SHA256}'"
    fi
  fi

  if [[ "$(jq -r 'has("spec")' "${MANIFEST}")" == "true" ]]; then
    [[ "$(jq -r '.spec | type' "${MANIFEST}")" == "object" ]] \
      || fail "the \"spec\" declaration must be an object with keys {decoder, enabled, num_speculative_tokens}"
    unknown="$(jq -r '.spec | keys[] | select(. != "decoder" and . != "enabled" and . != "num_speculative_tokens")' "${MANIFEST}")"
    [[ -z "${unknown}" ]] \
      || fail "the \"spec\" declaration carries unknown key(s): $(printf '%s' "${unknown}" | tr '\n' ' '); allowed keys are decoder, enabled, num_speculative_tokens"
    if [[ "$(jq -r '.spec | has("decoder")' "${MANIFEST}")" == "true" ]]; then
      [[ "$(jq -r '.spec.decoder | type' "${MANIFEST}")" == "string" ]] \
        || fail "spec.decoder must be a string (got $(jq -r '.spec.decoder | type' "${MANIFEST}"))"
      decoder="$(jq -r '.spec.decoder' "${MANIFEST}")"
    fi
    if [[ "$(jq -r '.spec | has("enabled")' "${MANIFEST}")" == "true" ]]; then
      [[ "$(jq -r '.spec.enabled | type' "${MANIFEST}")" == "boolean" ]] \
        || fail "spec.enabled must be a boolean (got $(jq -r '.spec.enabled | type' "${MANIFEST}"))"
      enabled="$(jq -r '.spec.enabled' "${MANIFEST}")"
    fi
    if [[ "$(jq -r '.spec | has("num_speculative_tokens")' "${MANIFEST}")" == "true" ]]; then
      [[ "$(jq -r '.spec.num_speculative_tokens | type' "${MANIFEST}")" == "number" ]] \
        || fail "spec.num_speculative_tokens must be an integer (got $(jq -r '.spec.num_speculative_tokens | type' "${MANIFEST}"))"
      raw_tokens="$(jq -r '.spec.num_speculative_tokens' "${MANIFEST}")"
    fi
  fi
fi

# --- resolve the decoder's envelope (fail-closed) ---------------------------
case "${decoder}" in
  mtp)
    SPEC_MAX_TOKENS=3
    CONTRACT_DEPTHS=".mtp_head.permitted_draft_depths"
    ;;
  *)
    fail "spec.decoder='${decoder}' is not a declarable decoder; this track declares mtp only"
    ;;
esac

# integer + structural 0..SPEC_MAX_TOKENS ceiling
printf '%s' "${raw_tokens}" | grep -Eq '^-?[0-9]+$' \
  || fail "spec.num_speculative_tokens must be an integer (got '${raw_tokens}')"
if (( raw_tokens < 0 || raw_tokens > SPEC_MAX_TOKENS )); then
  fail "spec.num_speculative_tokens=${raw_tokens} is outside the permitted range 0..${SPEC_MAX_TOKENS} for decoder ${decoder}"
fi

# --- derive the effective serve spec ----------------------------------------
spec="0"
draft="0"
if [[ "${enabled}" == "true" && "${raw_tokens}" -gt 0 ]]; then
  if ! jq -e "${CONTRACT_DEPTHS} | arrays and length > 0" >/dev/null 2>&1 < "${CONTRACT}"; then
    fail "track contract ${CONTRACT} is missing ${CONTRACT_DEPTHS}; failing closed"
  fi
  if [[ "$(jq -r --argjson n "${raw_tokens}" "(${CONTRACT_DEPTHS} | index(\$n)) != null" "${CONTRACT}")" != "true" ]]; then
    permitted="$(jq -r "${CONTRACT_DEPTHS} | map(tostring) | join(\", \")" "${CONTRACT}")"
    fail "spec.num_speculative_tokens=${raw_tokens} is not a contract-permitted ${decoder} draft depth (permitted_draft_depths: ${permitted})"
  fi
  spec="1"
  draft="${raw_tokens}"
fi

verify_weights_dir() {
  local weights_dir="$1"
  if [[ ! -d "${weights_dir}" ]]; then
    fail "weights directory not found at ${weights_dir}"
  fi
  if [[ "${CONTRACT_EMBEDDED}" == "true" ]]; then
    local index_path="${weights_dir}/model.safetensors.index.json"
    [[ -f "${index_path}" ]] || fail "pinned embedded MTP index missing at ${index_path}"
    local result actual_sha actual_bytes
    result="$(python3 - "${weights_dir}" <<'PY'
import hashlib, json, os, sys

weights_dir = sys.argv[1]
index_path = os.path.join(weights_dir, "model.safetensors.index.json")
with open(index_path, "r", encoding="utf-8") as fh:
    wm = json.load(fh).get("weight_map", {})

def is_mtp(name: str) -> bool:
    parts = name.split(".")
    while parts and parts[0] in ("model", "language_model"):
        parts = parts[1:]
    return len(parts) >= 2 and parts[0] == "mtp"

entries = sorted((k, v) for k, v in wm.items() if is_mtp(k))
if not entries:
    sys.stderr.write(f"checkpoint at {weights_dir} contains no embedded mtp.* tensors\n")
    sys.exit(1)

shards = sorted({v for _, v in entries})
h = hashlib.sha256()
total = 0
for shard in shards:
    shard_path = os.path.join(weights_dir, shard)
    if not os.path.isfile(shard_path):
        sys.stderr.write(f"missing embedded MTP shard {shard_path}\n")
        sys.exit(1)
    with open(shard_path, "rb") as sf:
        while True:
            buf = sf.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
            total += len(buf)
for tensor, shard in entries:
    h.update(f"{tensor}\t{shard}\n".encode("utf-8"))
print(f"{h.hexdigest()} {total}")
PY
)" || fail "failed computing embedded MTP provenance in ${weights_dir}"
    actual_sha="${result%% *}"
    actual_bytes="${result##* }"
    if [[ -n "${CONTRACT_BYTES}" && "${actual_bytes}" != "${CONTRACT_BYTES}" ]]; then
      fail "embedded MTP shards in ${weights_dir} byte count ${actual_bytes} does not match contract mtp_head.bytes ${CONTRACT_BYTES}"
    fi
    if (( actual_bytes > declared_max_bytes )); then
      fail "embedded MTP shards in ${weights_dir} byte count ${actual_bytes} exceeds max_bytes ${declared_max_bytes}"
    fi
    if [[ -n "${CONTRACT_SHA256}" && "${actual_sha}" != "${CONTRACT_SHA256}" ]]; then
      fail "embedded MTP provenance in ${weights_dir} SHA-256 ${actual_sha} does not match pinned mtp_head.sha256 ${CONTRACT_SHA256}"
    fi
  else
    local head_path="${weights_dir}/${declared_file:-mtp.safetensors}"
    if [[ "${spec}" != "1" && ! -f "${head_path}" ]]; then
      return 0
    fi
    [[ -f "${head_path}" ]] || fail "pinned inline MTP weights missing at ${head_path}"
    local actual_bytes actual_sha
    actual_bytes="$(wc -c < "${head_path}" | tr -d '[:space:]')"
    if [[ -n "${CONTRACT_BYTES}" && "${actual_bytes}" != "${CONTRACT_BYTES}" ]]; then
      fail "${head_path} byte count ${actual_bytes} does not match contract mtp_head.bytes ${CONTRACT_BYTES}"
    fi
    if (( actual_bytes > declared_max_bytes )); then
      fail "${head_path} byte count ${actual_bytes} exceeds max_bytes ${declared_max_bytes}"
    fi
    if [[ -n "${CONTRACT_SHA256}" ]]; then
      actual_sha="$(shasum -a 256 "${head_path}" | awk '{print $1}')"
      if [[ "${actual_sha}" != "${CONTRACT_SHA256}" ]]; then
        fail "${head_path} SHA-256 ${actual_sha} does not match pinned mtp_head.sha256 ${CONTRACT_SHA256}"
      fi
    fi
  fi
}

cmd="${1:-}"
shift || true
case "${cmd}" in
  speculative) echo "${spec}" ;;
  decoder)     echo "${decoder}" ;;
  draft-len)   echo "${draft}" ;;
  describe)    if [[ "${spec}" == "1" ]]; then echo "${decoder}${draft}"; else echo "serial"; fi ;;
  validate)
    weights_dir=""
    weights_flag_seen=0
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --weights)
          [[ $# -ge 2 ]] || fail "--weights requires a directory path"
          weights_flag_seen=1
          weights_dir="$2"
          shift 2
          ;;
        *)
          fail "unknown validate option '$1'"
          ;;
      esac
    done
    if [[ "${weights_flag_seen}" == "1" ]]; then
      [[ -n "${weights_dir}" ]] || fail "--weights requires a non-empty directory path"
      verify_weights_dir "${weights_dir}"
    fi
    ;;
  *)
    echo "spec-declaration.sh: usage: spec-declaration.sh {speculative|decoder|draft-len|describe|validate [--weights DIR]}" >&2
    exit 2
    ;;
esac
