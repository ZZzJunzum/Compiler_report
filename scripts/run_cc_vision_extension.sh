#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$1" && pwd)
session=$2
cores=$3
case=$4
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
[[ $case == shufflenetv2-x05 || $case == regnetx-400mf ]]
out="$root/reproduction/$session"
mkdir "$out" "$out/tmp"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu TMPDIR="$out/tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
assets="$root/assets/cc-budget"
cd "$root/bench"
python="$root/policy/bin/python"
runner=(nice -n 12 taskset -c "$cores" "$python" -B)
{
    date -Iseconds
    lscpu
    printf 'affinity=%s\n' "$cores"
    "$python" -m pip freeze
    cat /proc/loadavg
} > "$out/environment.txt"
"${runner[@]}" -m fusionscope.cc2027.diagnostic_budget --assets "$assets" --case "$case" --audit --out "$out/audit/$case"
"${runner[@]}" -m fusionscope.cc2027.runtime_trace --assets "$assets" --case "$case" --out "$out/profile/$case"
for process in {0..4}; do
    "${runner[@]}" -m fusionscope.cc2027.diagnostic_budget --assets "$assets" --case "$case" --process "$process" --out "$out/timing/$case/p$process"
done
"$python" -B -m fusionscope.cc2027.diagnostic_budget --transfer --only "$case" --out "$out" > "$out/summary.json"
"$python" -B -m fusionscope.cc2027.budget_comparison "$out/summary.json" --traces "$out/profile" > "$out/ranking.json"
date -Iseconds > "$out/finished.txt"
