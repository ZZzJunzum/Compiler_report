#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
session=${2:?session}
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
out="$root/reproduction/$session"
mkdir "$out" "$out/tmp"
export TMPDIR="$out/tmp" CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$root/bench"
runner=(nice -n 10 taskset -c "${FUSIONSCOPE_MATCHED_CPUS:-24-27}" "$root/stock/bin/python" -B
        -m fusionscope.ispass2027.paced_service --assets "$root/assets")
for i in 0 1 2; do
    for case in squeezenet11 bert-attention-s64; do
        "${runner[@]}" --case "$case" --process "$i" --out "$out/$case-$i.json"
    done
done
"$root/stock/bin/python" -B -m fusionscope.ispass2027.paced_service --out "$out" --summarize > "$out/summary.json"
date -Iseconds > "$out/finished.txt"
