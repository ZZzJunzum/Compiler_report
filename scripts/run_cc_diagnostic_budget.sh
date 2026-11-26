#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?project directory}" && pwd)
session=${2:?session name}
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
assets=${FUSIONSCOPE_CC_ASSETS:-$root/assets}
out="$root/reproduction/$session"
mkdir "$out"
mkdir "$out/tmp"
export TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$root/bench"
python="$root/policy/bin/python"
cores=${FUSIONSCOPE_MANY_CPUS:-24-27}
{
    date -Iseconds
    uname -sr
    lscpu
    printf 'affinity=%s\n' "$cores"
    "$python" -m pip freeze
    cat /proc/loadavg
} > "$out/environment.txt"
runner=(nice -n 12 taskset -c "$cores" "$python" -B -m fusionscope.cc2027.diagnostic_budget)
"${runner[@]}" --coverage --assets "$assets" --out "$out/coverage"
mapfile -t cases < <("$python" -c 'from fusionscope.cc2027.diagnostic_budget import REQUESTS; print(*REQUESTS, sep="\n")')
[[ ${#cases[@]} == 4 ]]
for case in "${cases[@]}"; do
    "${runner[@]}" --audit --assets "$assets" --case "$case" --out "$out/audit/$case"
done
for process in {0..4}; do
    for case in "${cases[@]}"; do
        "${runner[@]}" --assets "$assets" --case "$case" --process "$process" --out "$out/timing/$case/p$process"
    done
done
"$python" -B -m fusionscope.cc2027.diagnostic_budget --out "$out" > "$out/summary.json"
cat /proc/loadavg > "$out/load-end.txt"
date -Iseconds > "$out/finished.txt"
