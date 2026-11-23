#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
session=${2:?session name}
one=${FUSIONSCOPE_ONE_CPU:-20}
many=${FUSIONSCOPE_MANY_CPUS:-20-23}
python="$root/policy/bin/python"
output="$root/reproduction/$session"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$root/bench"
mkdir "$output"
lscpu > "$output/host.txt"
date -Iseconds > "$output/started.txt"
for mask in "$one" "$many"; do
    for process in 0 1 2 3 4; do
        for case_name in two_sites_small two_sites_large large_work t_E1_chain; do
            nice -n 12 taskset -c "$mask" "$python" -B -m fusionscope.ispass2027.measure \
                --case "$case_name" --target convert_reduce_fusion --caps 1 2 \
                --global-off --process-index "$process" --warmup 10 --rounds 36 \
                --out "$output/$mask/$case_name/p$process"
        done
    done
done
date -Iseconds > "$output/finished.txt"
