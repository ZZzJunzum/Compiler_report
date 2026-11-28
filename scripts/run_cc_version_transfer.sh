#!/usr/bin/env bash
set -euo pipefail
project=$1 session=$2
cd "$session/experiment-source"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$session/tmp"
for version in 082 0901; do
    python="$session/env/bin/python"
    [[ $version == 082 ]] || python="$project/policy/bin/python"
    result="$session/paired-$version"
    if [[ ! -s "$result/inventory/inventory.json" ]]; then
        nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.version_transfer "$result/inventory" --inventory
    fi
    mapfile -t cases < <("$python" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(*(c for c,r in d["cases"].items() if len(r["candidates"])==1),sep="\n")' "$result/inventory/inventory.json")
    for case in "${cases[@]}"; do
        if [[ ! -s "$result/audit/$case/run.json" ]]; then
            nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.partition_probe \
                --case "$case" --out "$result/audit/$case" --audit
        fi
        for process in 0 1 2 3 4; do
            if [[ ! -s "$result/timing/$case/p$process/run.json" ]]; then
                nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.partition_probe \
                    --case "$case" --out "$result/timing/$case/p$process" --process "$process"
            fi
        done
    done
    "$python" -B -m fusionscope.cc2027.version_transfer "$result" > "$result/expected.json"
done
date -Iseconds > "$session/paired-finished.txt"
