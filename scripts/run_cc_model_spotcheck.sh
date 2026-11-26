#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
session=${2:?session}
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
out="$root/reproduction/$session"
mkdir "$out"
mkdir "$out/tmp"
export TMPDIR="$out/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
cd "$root/bench"
cores=${FUSIONSCOPE_MATCHED_CPUS:-24-27}
invoke=(nice -n 12 taskset -c "$cores" "$root/policy/bin/python" -B -m fusionscope.cc2027.partition_probe
        --assets "$root/assets/cc-budget" --rounds 64 --warmup 12)
for case in bert-attention-s16 bert-attention-s128 resnet18-b1; do
    "${invoke[@]}" --case "$case" --audit --out "$out/audit/$case"
    for process in 0 1 2 3 4; do
        "${invoke[@]}" --case "$case" --process "$process" --out "$out/timing/$case/p$process"
    done
done
"$root/policy/bin/python" -B -m fusionscope.cc2027.model_report "$out" \
    --case bert-attention-s16 --case bert-attention-s128 --case resnet18-b1 > "$out/summary.json"
date -Iseconds > "$out/finished.txt"
