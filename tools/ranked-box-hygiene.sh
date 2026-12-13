#!/usr/bin/env bash
# ranked-box-hygiene.sh -- non-destructive pre-job daemon, power, memory, and
# thermal hygiene gate for ranked Apple Silicon M5 Max benchmark runs (X7).
#
# Runs inside `.github/workflows/benchmark.yml` (trusted, outside editablePaths)
# with zero sudo required. Fails closed on conditions known to corrupt timing:
#   1. Spotlight indexing enabled on /, /System/Volumes/Data, or /System/Volumes/Preboot.
#   2. Any competing bench-worker, benchd, unrelated Runner.Listener,
#      Darkbloom inference provider, or Python/local inference server process.
#   3. Battery power (must be on AC Power when a battery is present).
#   4. Unpinned or insufficient iogpu.wired_limit_mb (enforces >= 98304 MB in
#      official mode or whenever MLXFAST_MIN_WIRED_LIMIT_MB is set).
#   5. Missing fan helper (io.darkbloom.fan-helper) when MLXFAST_REQUIRE_FAN_HELPER=1.
#   6. Missing macmon/jq (in official mode) or elevated GPU temperature above
#      MLXFAST_HYGIENE_MAX_GPU_TEMP_C (unless MLXFAST_HYGIENE_SKIP_TEMP=1).
#
# Usage: ./tools/ranked-box-hygiene.sh
set -euo pipefail

fail=0
official=0
if [[ "${RUNNER_ENVIRONMENT:-}" == "self-hosted" || "${MLXFAST_OFFICIAL_BENCHMARK_RUN:-0}" == "1" ]]; then
  official=1
fi

err() {
  echo "::error::ranked-box-hygiene: $*" >&2
  fail=1
}
info() {
  echo "ranked-box-hygiene: $*"
}

# 1. Spotlight indexing disabled on root, data, and Preboot volumes
if command -v mdutil >/dev/null 2>&1; then
  for vol in "/" "/System/Volumes/Data" "/System/Volumes/Preboot"; do
    [[ -d "${vol}" ]] || continue
    status="$(mdutil -s "${vol}" 2>&1 || true)"
    if printf '%s' "${status}" | grep -qi "Indexing enabled"; then
      err "Spotlight indexing is ENABLED on ${vol} (${status}); disable with 'sudo mdutil -i off ${vol}' before ranked runs"
    else
      info "spotlight ok on ${vol}: $(printf '%s' "${status}" | tr '\n' ' ' | sed 's/[[:space:]]\+/ /g')"
    fi
  done
else
  info "mdutil not present (non-macOS host); skipping Spotlight check"
fi

# 2. Zero competing GPU benchmark workers, unrelated Runner.Listener, Darkbloom
#    inference providers, or local Python/LLM serving processes.
# Build the set of our own ancestor PIDs so a live Actions runner does not
# flag its own Runner.Listener parent chain.
ancestor_pids=" $$ "
cur_pid="$$"
for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
  ppid="$(ps -o ppid= -p "${cur_pid}" 2>/dev/null | tr -d '[:space:]' || true)"
  [[ -n "${ppid}" && "${ppid}" != "0" && "${ppid}" != "1" ]] || break
  ancestor_pids="${ancestor_pids}${ppid} "
  cur_pid="${ppid}"
done

check_competing() {
  local pattern="$1" label="$2"
  local line pid comm
  while IFS= read -r line; do
    [[ -n "${line}" ]] || continue
    pid="${line%% *}"
    comm="${line#* }"
    if [[ "${ancestor_pids}" == *" ${pid} "* ]]; then
      continue
    fi
    # Never false-positive on the installed thermal fan helper daemon.
    if [[ "${comm}" == "/Library/PrivilegedHelperTools/io.darkbloom.fan-helper"* ]]; then
      continue
    fi
    err "competing ${label} process detected (pid=${pid}: ${comm}); box is not isolated"
  done < <(pgrep -fl "${pattern}" 2>/dev/null || true)
}

check_competing '(^|/)bench-worker([[:space:]]|$)' "bench-worker"
check_competing '(^|/)benchd([[:space:]]|$)' "benchd"
check_competing 'Runner\.Listener' "Runner.Listener"
check_competing '(^|/)darkbloom-provider([[:space:]]|$)|(^|/)d-inference([[:space:]]|$)|darkbloom-dev|io\.darkbloom\.provider' "Darkbloom provider"
check_competing 'mlx_lm\.server|(^|[[:space:]])vllm([[:space:]]|$)|(^|/)llama-server([[:space:]]|$)|ollama[[:space:]]+serve|(^|[[:space:]])uvicorn([[:space:]]|$)' "inference server"

# 3. AC power check (when a battery is present)
if command -v pmset >/dev/null 2>&1; then
  batt="$(pmset -g batt 2>&1 || true)"
  if printf '%s' "${batt}" | grep -qi "Battery Power"; then
    err "host is running on Battery Power; ranked timing requires AC Power (${batt})"
  else
    info "power ok: $(printf '%s' "${batt}" | head -n 1)"
  fi
fi

# 4. Wired GPU memory limit check
if command -v sysctl >/dev/null 2>&1; then
  wired_mb="$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo "")"
  if [[ -n "${MLXFAST_MIN_WIRED_LIMIT_MB:-}" ]]; then
    min_wired="${MLXFAST_MIN_WIRED_LIMIT_MB}"
  elif (( official == 1 )); then
    min_wired="98304"
  else
    min_wired="0"
  fi
  if [[ -n "${wired_mb}" ]]; then
    info "iogpu.wired_limit_mb=${wired_mb} (min=${min_wired})"
    if [[ "${min_wired}" =~ ^[1-9][0-9]*$ ]] && (( wired_mb < min_wired )); then
      err "iogpu.wired_limit_mb (${wired_mb}) is below required minimum ${min_wired}"
    fi
  elif (( official == 1 )) && [[ "$(uname -s)" == "Darwin" ]]; then
    err "iogpu.wired_limit_mb not reported on macOS official host"
  else
    info "iogpu.wired_limit_mb not reported on this host"
  fi
fi

# 5. Fan helper check: require root (uid=0) privileged executable path or running system launchd job
# (never trust unprivileged argv matching via pgrep -f / ps args).
is_root_privileged_helper_running() {
  local helper_path="$1" label="$2"
  if ps -e -o uid=,comm= 2>/dev/null | awk -v p="${helper_path}" '{ uid=$1; sub(/^[[:space:]]*[0-9]+[[:space:]]+/, ""); if (uid == 0 && $0 == p) found=1 } END { exit(found ? 0 : 1) }'; then
    return 0
  fi
  if command -v launchctl >/dev/null 2>&1 \
    && launchctl print "system/${label}" 2>/dev/null | grep -Eq '^[[:space:]]*state = running$'; then
    return 0
  fi
  return 1
}

fan_helper_name=""
if is_root_privileged_helper_running "/Library/PrivilegedHelperTools/io.darkbloom.fan-helper" "io.darkbloom.fan-helper"; then
  fan_helper_name="io.darkbloom.fan-helper"
elif is_root_privileged_helper_running "/Library/PrivilegedHelperTools/com.crystalidea.macsfancontrol.smcwrite" "com.crystalidea.macsfancontrol.smcwrite"; then
  fan_helper_name="com.crystalidea.macsfancontrol.smcwrite"
fi
if [[ -n "${fan_helper_name}" ]]; then
  info "thermal helper active: ${fan_helper_name}"
elif [[ "${MLXFAST_REQUIRE_FAN_HELPER:-0}" == "1" ]]; then
  err "required root thermal helper (io.darkbloom.fan-helper or com.crystalidea.macsfancontrol.smcwrite) is not active"
else
  info "thermal helper io.darkbloom.fan-helper not detected (advisory)"
fi

# 6. Thermal settle check (fail closed on missing macmon/jq in official mode)
if [[ "${MLXFAST_HYGIENE_SKIP_TEMP:-0}" != "1" ]]; then
  macmon_bin="${MLXFAST_MACMON_BIN:-${MLXFAST_MACMON:-}}"
  if [[ -z "${macmon_bin}" ]] && command -v macmon >/dev/null 2>&1; then
    macmon_bin="$(command -v macmon)"
  fi
  if [[ -z "${macmon_bin}" && -x /opt/homebrew/bin/macmon ]]; then
    macmon_bin="/opt/homebrew/bin/macmon"
  fi
  if [[ -z "${macmon_bin}" || ! -x "${macmon_bin}" ]]; then
    if (( official == 1 )); then
      err "macmon not found in official mode; refusing to skip thermal hygiene check"
    else
      info "macmon not found (non-official mode); skipping thermal check"
    fi
  elif ! command -v jq >/dev/null 2>&1; then
    if (( official == 1 )); then
      err "jq not found in official mode; refusing to skip thermal hygiene check"
    else
      info "jq not found (non-official mode); skipping thermal check"
    fi
  else
    gpu_temp="$("${macmon_bin}" pipe -s1 2>/dev/null | jq -r '.temp.gpu_temp_avg // empty' || true)"
    max_temp="${MLXFAST_HYGIENE_MAX_GPU_TEMP_C:-60}"
    if [[ -n "${gpu_temp}" ]]; then
      info "gpu_temp_avg=${gpu_temp}C (pre-job ceiling=${max_temp}C)"
      if [[ "$(jq -n --argjson t "${gpu_temp}" --argjson m "${max_temp}" '$t > $m')" == "true" ]]; then
        err "GPU temperature ${gpu_temp}C exceeds pre-job hygiene ceiling ${max_temp}C"
      fi
    elif (( official == 1 )); then
      err "macmon returned no gpu_temp_avg sample in official mode"
    fi
  fi
fi

# 7. Dedicated runner UID isolation check (fail-closed when required)
if [[ "${MLXFAST_REQUIRE_ISOLATED_RUNNER:-0}" == "1" ]]; then
  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd -P)"
  if [[ ! -x "${script_dir}/verify-runner-isolation.sh" ]]; then
    err "MLXFAST_REQUIRE_ISOLATED_RUNNER=1 but ${script_dir}/verify-runner-isolation.sh is missing or not executable"
  elif ! "${script_dir}/verify-runner-isolation.sh"; then
    err "runner UID isolation verification failed (see verify-runner-isolation.sh diagnostics above)"
  else
    info "runner UID isolation verified"
  fi
fi

[[ "${fail}" == "0" ]] || exit 1
info "all pre-job hygiene checks passed"
