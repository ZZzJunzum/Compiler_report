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
for case in bert-attention-s128 resnet18-b1 squeezenet11 mobilenetv2 maxabs-large-heavy bert-attention-s16; do
    nice -n 10 taskset -c "${FUSIONSCOPE_MATCHED_CPUS:-24-27}" "$root/policy/bin/python" -B \
      -m fusionscope.cc2027.runtime_trace --assets "$root/assets/cc-budget" --case "$case" --out "$out/$case"
done
date -Iseconds > "$out/finished.txt"
