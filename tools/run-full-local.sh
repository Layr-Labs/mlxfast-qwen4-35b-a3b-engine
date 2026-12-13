#!/usr/bin/env bash
# Operator helper to run two calibration rounds and three official serial-null
# verifications on a prepared ranked M5 Max host.
#
# Requires MLXFAST_BASELINE_WORKSPACE and MLXFAST_QWEN38_GOLDEN_DIR in the
# caller environment (staged out of band on the ranked box).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
OUT="${1:?usage: run-full-local.sh OUTPUT_DIRECTORY}"
: "${MLXFAST_BASELINE_WORKSPACE:?MLXFAST_BASELINE_WORKSPACE must point to the staged baseline workspace}"
: "${MLXFAST_QWEN38_GOLDEN_DIR:?MLXFAST_QWEN38_GOLDEN_DIR must point to the staged goldens directory}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd -P)"
cd "$ROOT"
export BENCHD="$(python3 tools/pinned-benchd.py)"
export BENCHD_BIN_DIR="$(dirname "$BENCHD")"
export MLXFAST_BENCHD_SOURCE_COMMIT=3101418f95eb074cc9c100f8dc61cc85cc924155
export MLXFAST_QWEN_MTP_TRACK_ID=qwen4-35b-a3b-mlx-v1
export DARKBLOOM_QWEN4_PLE_RESIDENCY=memory
export DARKBLOOM_QWEN4_HC_PREFILL_NAX=1
export DARKBLOOM_QWEN4_RESERVED_TOKEN_MASK=1
export DARKBLOOM_QWEN4_DECODE_STEPS_BETWEEN_CHUNKS=2
export MLXFAST_MAX_WEIGHTS_BYTES=47244640256
export RUNNER_NAME="${RUNNER_NAME:-m5}"
export MLXFAST_CALIBRATION_PASSES="${MLXFAST_CALIBRATION_PASSES:-3}"
CONTRACT=fixtures/qwen4_35b_a3b_mlx_v1_track.json
sudo -n true
python3 - "$OUT/daemon-before.json" <<'PY'
import json,pathlib,subprocess,sys
rows=[]
for line in subprocess.check_output(['ps','-axo','pid=,stat=,comm='],text=True).splitlines():
 p,s,c=line.strip().split(None,2)
 if pathlib.Path(c).name in ('mediaanalysisd','photoanalysisd'):rows.append({'pid':int(p),'stat':s,'command':c})
pathlib.Path(sys.argv[1]).write_text(json.dumps(rows,indent=2)+'\n')
PY
restore() {
  local status=$?
  trap - EXIT INT TERM
  set +e
  python3 - "$OUT/daemon-after.json" "$status" <<'PY'
import json,pathlib,subprocess,sys
signals={}
for name in ('mediaanalysisd','photoanalysisd'):
 r=subprocess.run(['sudo','-n','pkill','-CONT','-x',name],capture_output=True,text=True)
 signals[name]={'exit_code':r.returncode,'stderr':r.stderr}
rows=[]
for line in subprocess.check_output(['ps','-axo','pid=,stat=,comm='],text=True).splitlines():
 p,s,c=line.strip().split(None,2)
 if pathlib.Path(c).name in signals:rows.append({'pid':int(p),'stat':s,'command':c})
restored=all(x['exit_code'] in (0,1) for x in signals.values()) and all('T' not in x['stat'] for x in rows)
pathlib.Path(sys.argv[1]).write_text(json.dumps({'signals':signals,'processes':rows,
 'daemons_restored':restored,'run_exit_code':int(sys.argv[2])},indent=2)+'\n')
if not restored:sys.exit(1)
PY
  local restore_status=$?
  if [[ "$restore_status" -ne 0 ]]; then exit "$restore_status"; fi
  exit "$status"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
sudo -n killall -9 MTLCompilerService 2>/dev/null || true
for daemon in mediaanalysisd photoanalysisd; do
  sudo -n pkill -STOP -x "$daemon" 2>/dev/null || [[ "$?" -eq 1 ]]
done
for round in 1 2; do
  echo "calibration round $round" > "$OUT/phase.txt"
  tools/calibrate-box.sh "${RUNNER_NAME}" "$OUT/${RUNNER_NAME}-round${round}.json" > "$OUT/calibration-round${round}.log" 2>&1
  "$BENCHD" validate-calibration --calibration "$OUT/${RUNNER_NAME}-round${round}.json" --contract "$CONTRACT" \
    > "$OUT/calibration-round${round}-validation.log" 2>&1
done
export MLXFAST_BASELINE_CALIBRATION="$OUT/${RUNNER_NAME}-round2.json"
for run in 1 2 3; do
  echo "official serial null $run" > "$OUT/phase.txt"
  mkdir -p "$OUT/null-$run"
  export MLXFAST_SCORE_PATH="$OUT/null-$run/score.json"
  tools/qwen4-35b-a3b-measure-and-score.sh > "$OUT/null-$run/run.log" 2>&1
  python3 - "$MLXFAST_SCORE_PATH" <<'PY'
import hashlib,json,pathlib,sys
p=pathlib.Path(sys.argv[1]);data=p.read_bytes();pin=p.with_name(p.name+'.sha256').read_text().split()[0]
assert hashlib.sha256(data).hexdigest()==pin,'score sidecar mismatch'
doc=json.loads(data)
assert isinstance(doc['score'],(int,float)) and 0.98<=doc['score']<=1.02,doc['score']
print('sealed serial null accepted',doc['score'])
PY
done
echo 'calibration and official nulls complete' > "$OUT/phase.txt"
