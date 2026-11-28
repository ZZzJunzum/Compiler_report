#!/usr/bin/env bash
set -euo pipefail
root=$1
cores=$2
session=$3
cd "$session/source"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runner=(nice -n 12 taskset -c "$cores" "$root/policy/bin/python" -B)
for case in shufflenetv2-x05-logits efficientnet-b0-logits; do
    mkdir "$session/$case"
    for process in 0 1 2 3 4; do
        "${runner[@]}" -m fusionscope.cc2027.classifier_layout "$session/$case" \
            --case "$case" --assets "$root/assets/cc-budget" --process "$process"
    done
    "${runner[@]}" -m fusionscope.cc2027.classifier_layout "$session/$case" > "$session/$case/summary.json"
done
date -Iseconds > "$session/finished.txt"
