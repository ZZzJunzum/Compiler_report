#!/usr/bin/env bash
set -euo pipefail
project=$1 variant=$2
cd "$variant/experiment-source"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$variant/tmp"
for case in npbench-go_fast-S npbench-jacobi_2d-S npbench-softmax-S npbench-covariance-S npbench-stockham_fft-S; do
    for process in 0 1 2; do
        if [[ ! -s "$variant/stability/$case/p$process/run.json" ]]; then
            nice -n 12 taskset -c 24-27 "$variant/env/bin/python" -B -m fusionscope.cc2027.public_stability \
                "$variant/stability/$case/p$process" --assets "$project/assets/cc-budget" --case "$case" --process "$process"
        fi
    done
done
"$variant/env/bin/python" -B -m fusionscope.cc2027.public_stability "$variant/stability" --extended > "$variant/stability/expected.json"
date -Iseconds > "$variant/stability-finished.txt"
