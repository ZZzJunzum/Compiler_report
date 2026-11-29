#!/usr/bin/env bash
set -euo pipefail
project=$1 session=$2
cd "$session/experiment-source"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$session/tmp"
python="$project/policy/bin/python"
for name in mandelbrot1 mandelbrot2 nbody softmax; do
  for policy in static dynamic; do
    case="npbench-$name-S"
    [[ $policy != dynamic ]] || case="$case-dynamic"
    nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.npbench_inventory \
      --assets "$project/assets/cc-budget" --out "$session/inventory" --case "$case"
    eligible=$("$python" - "$session/inventory/$case/record.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1])); print(len(r.get('eligible',[])) if r['status']=='validated' else -1)
PY
)
    if [[ $eligible -le 0 ]]; then continue; fi
    if ! nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.diagnostic_budget \
      --assets "$project/assets/cc-budget" --out "$session/audit/$case" --case "$case" --audit \
      > "$session/$case-audit.log" 2>&1; then
      "$python" - "$session/$case-failure.json" <<'PY'
import json,sys
json.dump({'status':'scope_audit_failed','detail':'See preserved audit log and compiler artifacts'},open(sys.argv[1],'w'),indent=2)
PY
      continue
    fi
    nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.runtime_trace \
      --assets "$project/assets/cc-budget" --out "$session/profile/$case" --case "$case" --global-only
    for process in 0 1 2 3 4; do
      nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.diagnostic_budget \
        --assets "$project/assets/cc-budget" --out "$session/timing/$case/p$process" --case "$case" --process "$process"
    done
    "$python" -B -m fusionscope.cc2027.differential_screen "$session" --case "$case" > "$session/$case-report.json"
  done
done
date -Iseconds > "$session/finished.txt"
