#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
session=${2:?session name}
one=${FUSIONSCOPE_ONE_CPU:-20}
many=${FUSIONSCOPE_MANY_CPUS:-20-23}
processes=${FUSIONSCOPE_PROCESSES:-5}
rounds=${FUSIONSCOPE_ROUNDS:-24}
panel=${FUSIONSCOPE_GROUPING_PANEL:-development}
python="$root/stock/bin/python"
output="$root/reproduction/$session"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$root/bench"
mkdir "$output"
lscpu > "$output/host.txt"
date -Iseconds > "$output/started.txt"
for mask in "$one" "$many"; do
    for ((index=0; index<processes; index++)); do
        nice -n 12 taskset -c "$mask" "$python" -B -m fusionscope.ispass2027.grouping_benchmark \
            "$output/$mask/p$index" --process "$index" --rounds "$rounds" --panel "$panel"
    done
done
"$python" -B -m fusionscope.ispass2027.grouping_benchmark "$output" --summarize "$processes" --panel "$panel"
date -Iseconds > "$output/finished.txt"
