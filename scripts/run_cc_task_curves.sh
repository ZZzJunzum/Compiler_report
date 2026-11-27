#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$1" && pwd)
session=$2
cores=$3
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
out="$root/reproduction/$session"
mkdir "$out" "$out/tmp"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu TMPDIR="$out/tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$root/bench"
python="$root/policy/bin/python"
runner=(nice -n 10 taskset -c "$cores" "$python" -B -m fusionscope.cc2027.task_curve)
date -Iseconds > "$out/start.txt"
mapfile -t cases < <("$python" -B -c 'from fusionscope.cc2027.task_curve import CASES; print(*CASES, sep="\n")')
for case in "${cases[@]}"; do
    "${runner[@]}" --assets "$root/assets/cc-budget" --case "$case" --audit --out "$out/audit/$case"
    for process in {0..4}; do
        "${runner[@]}" --assets "$root/assets/cc-budget" --case "$case" --process "$process" --out "$out/timing/$case/p$process"
    done
done
"$python" -B -m fusionscope.cc2027.task_curve --out "$out" > "$out/summary.json"
date -Iseconds > "$out/finished.txt"
