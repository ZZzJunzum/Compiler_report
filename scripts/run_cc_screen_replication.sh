#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
cores=${2:?four-core affinity}
out=$(cd "${3:?session directory}" && pwd)
repo=$(cd "${4:?source directory}" && pwd)
shift 4
mkdir "$out/tmp"
export TMPDIR="$out/tmp" CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$repo"
runner=(nice -n 12 taskset -c "$cores" "$root/policy/bin/python" -B)
{
    date -Iseconds
    printf 'affinity=%s\n' "$cores"
    lscpu
    sha256sum fusionscope/cc2027/{diagnostic_budget,differential_screen,runtime_trace}.py
    "${runner[@]}" -c 'import jax; print(jax.__version__, jax.lib.__version__)'
} > "$out/environment.txt"
for workload in "$@"; do
    printf '%s %s\n' "$(date -Iseconds)" "$workload"
    args=(--case "$workload" --assets "$root/assets/cc-budget")
    "${runner[@]}" -m fusionscope.cc2027.runtime_trace "${args[@]}" --global-only --out "$out/profile/$workload"
    "${runner[@]}" -m fusionscope.cc2027.diagnostic_budget "${args[@]}" --audit --out "$out/audit/$workload"
    for process in {0..4}; do
        "${runner[@]}" -m fusionscope.cc2027.diagnostic_budget "${args[@]}" --process "$process" --out "$out/timing/$workload/p$process"
    done
    "${runner[@]}" -m fusionscope.cc2027.differential_screen "$out" --case "$workload" > "$out/$workload-report.json"
done
date -Iseconds > "$out/finished.txt"
