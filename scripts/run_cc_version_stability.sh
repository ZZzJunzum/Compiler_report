#!/usr/bin/env bash
set -euo pipefail
project=$1 session=$2
cd "$session/experiment-source"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$session/tmp"
for version in 082 0901; do
    python="$session/env/bin/python"
    [[ $version == 082 ]] || python="$project/policy/bin/python"
    result="$session/stability-$version"
    for case in npbench-go_fast-S npbench-jacobi_2d-S npbench-softmax-S npbench-covariance-S npbench-stockham_fft-S; do
        for process in 0 1 2; do
            if [[ ! -s "$result/$case/p$process/run.json" ]]; then
                nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.public_stability \
                    "$result/$case/p$process" --assets "$project/assets/cc-budget" --case "$case" --process "$process"
            fi
        done
    done
    "$python" -B -m fusionscope.cc2027.public_stability "$result" --extended > "$result/expected.json"
done
date -Iseconds > "$session/stability-finished.txt"
