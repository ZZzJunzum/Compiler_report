#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$1" && pwd)
cores=$2
out="$root/reproduction/cc-20261127-mobile-followup"
mkdir "$out" "$out/tmp"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu TMPDIR="$out/tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$root/bench"
python="$root/policy/bin/python"
runner=(nice -n 12 taskset -c "$cores" "$python" -B -m fusionscope.cc2027.diagnostic_budget)
case=mobilenetv2-b4
candidates=(
    add_clamp_fusion.8 broadcast_add_fusion.7
    bitcast_reduce_fusion.1 bitcast_reduce_fusion broadcast_multiply_fusion
    broadcast_clamp_fusion.9 broadcast_clamp_fusion.7 add_clamp_fusion.21
    transpose_copy_fusion transpose_copy_fusion.1
)
if (( $# > 2 )); then
    candidates=("${@:3}")
fi
args=(--assets "$root/assets/cc-budget" --case "$case")
for candidate in "${candidates[@]}"; do
    args+=(--candidate "$candidate")
done
printf 'affinity=%s\n' "$cores" > "$out/environment.txt"
date -Iseconds > "$out/start.txt"
"${runner[@]}" "${args[@]}" --audit --out "$out/audit/$case"
for process in {0..4}; do
    "${runner[@]}" "${args[@]}" --process "$process" --out "$out/timing/$case/p$process"
done
"$python" -B -m fusionscope.cc2027.diagnostic_budget --transfer --only "$case" --out "$out" > "$out/summary.json"
date -Iseconds > "$out/finished.txt"
