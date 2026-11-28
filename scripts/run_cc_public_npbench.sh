#!/usr/bin/env bash
set -euo pipefail
root=$1 cores=$2 session=$3
cd "$session/source"
export TMPDIR="$session/tmp" CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$TMPDIR"
runner=(nice -n 12 taskset -c "$cores" "$root/policy/bin/python" -B)
mapfile -t cases < <("$root/policy/bin/python" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(*(k for k,v in d.items() if v["status"]=="validated" and v["eligible"]),sep="\n")' "$session/inventory/summary.json")
for case in "${cases[@]}"; do
    if [[ -s "$session/$case-report.json" || -s "$session/$case-failure.json" ]]; then continue; fi
    args=(--case "$case" --assets "$root/assets/cc-budget")
    if [[ ! -s "$session/profile/$case/summary.json" ]]; then
        "${runner[@]}" -m fusionscope.cc2027.runtime_trace "${args[@]}" --global-only --out "$session/profile/$case"
    fi
    if [[ ! -s "$session/audit/$case/run.json" ]]; then
        if [[ -e "$session/audit/$case" ]]; then
            mkdir -p "$session/failed-attempts"
            mv "$session/audit/$case" "$session/failed-attempts/$case"
        fi
        if ! "${runner[@]}" -m fusionscope.cc2027.diagnostic_budget "${args[@]}" --audit --out "$session/audit/$case" > "$session/$case-audit.log" 2>&1; then
            "$root/policy/bin/python" - "$session" "$case" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); case=sys.argv[2]
(root/f"{case}-failure.json").write_text(json.dumps({"case":case,"status":"scope_audit_failed", "reason":(root/f"{case}-audit.log").read_text()[-4000:]},indent=2)+"\n")
PY
            continue
        fi
    fi
    for process in {0..4}; do
        if [[ ! -s "$session/timing/$case/p$process/run.json" ]]; then
            "${runner[@]}" -m fusionscope.cc2027.diagnostic_budget "${args[@]}" --process "$process" --out "$session/timing/$case/p$process"
        fi
    done
    "${runner[@]}" -m fusionscope.cc2027.differential_screen "$session" --case "$case" > "$session/$case-report.json"
done
date -Iseconds > "$session/finished.txt"
