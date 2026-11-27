#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$1" && pwd)
cores=$2
shift 2
out="$root/reproduction/cc-20261128-screen"
mkdir "$out" "$out/tmp"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu TMPDIR="$out/tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$root/bench"
python="$root/policy/bin/python"
runner=(nice -n 12 taskset -c "$cores" "$python" -B)
{
    date -Iseconds
    printf 'affinity=%s\n' "$cores"
    lscpu
    "$python" -m pip freeze
} > "$out/environment.txt"
for case in "$@"; do
    printf '%s %s\n' "$(date -Iseconds)" "$case"
    args=(--case "$case" --assets "$root/assets/cc-budget")
    "${runner[@]}" -m fusionscope.cc2027.runtime_trace "${args[@]}" --out "$out/profile/$case"
    "${runner[@]}" -m fusionscope.cc2027.diagnostic_budget "${args[@]}" --audit --out "$out/audit/$case"
    for process in {0..4}; do
        "${runner[@]}" -m fusionscope.cc2027.diagnostic_budget "${args[@]}" --process "$process" --out "$out/timing/$case/p$process"
    done
    "$python" -B -m fusionscope.cc2027.diagnostic_budget --transfer --only "$case" --out "$out" > "$out/$case-summary.json"
done
date -Iseconds > "$out/finished.txt"
