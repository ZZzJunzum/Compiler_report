#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project}" && pwd)
session=${2:?session}
panel=${3:?panel}
first=${4:?first physical core}
out="$root/reproduction/$session"
mkdir "$out" "$out/tmp"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR="$out/tmp"
cd "$root/bench"
python="$root/policy/bin/python"
assets="$root/assets/cc-budget"
{
    date -Iseconds
    lscpu -e=CPU,CORE,SOCKET
    "$python" -c 'from importlib.metadata import version; print(version("jax"),version("jaxlib"))'
    sha256sum fusionscope/cc2027/{partition_probe,diagnostic_budget,scaling_report,runtime_trace}.py
} > "$out/environment.txt"
if [[ $panel == scaling ]]; then
    mapfile -t cases < <("$python" -c 'from fusionscope.cc2027.partition_probe import CASES; print(*CASES, sep="\n")')
    for item in two:2 four:4 eight:8; do
        name=${item%:*}
        cores=${item#*:}
        invoke=(nice -n 12 taskset -c "$first-$((first + cores - 1))" "$python" -B -m fusionscope.cc2027.partition_probe)
        for case in "${cases[@]}"; do
            "${invoke[@]}" --case "$case" --audit --out "$out/audit/$name/$case"
            for process in 0 1 2 3 4; do
                "${invoke[@]}" --case "$case" --process "$process" --out "$out/$name/$case/p$process"
            done
        done
    done
    "$python" -B -m fusionscope.cc2027.scaling_report "$out" > "$out/summary.json"
else
    [[ $panel == transfer ]]
    mapfile -t cases < <("$python" -c 'from fusionscope.cc2027.diagnostic_budget import TRANSFER_REQUESTS; print(*TRANSFER_REQUESTS, sep="\n")')
    invoke=(nice -n 12 taskset -c "$first-$((first + 3))" "$python" -B)
    for case in "${cases[@]}"; do
        "${invoke[@]}" -m fusionscope.cc2027.diagnostic_budget --assets "$assets" --case "$case" --audit --out "$out/audit/$case"
        "${invoke[@]}" -m fusionscope.cc2027.runtime_trace --assets "$assets" --case "$case" --out "$out/profile/$case"
        for process in 0 1 2 3 4; do
            "${invoke[@]}" -m fusionscope.cc2027.diagnostic_budget --assets "$assets" --case "$case" --process "$process" --out "$out/timing/$case/p$process"
        done
    done
    "$python" -B -m fusionscope.cc2027.diagnostic_budget --out "$out" --transfer > "$out/summary.json"
    "$python" -B -m fusionscope.cc2027.budget_comparison "$out/summary.json" --traces "$out/profile" > "$out/ranking.json"
fi
date -Iseconds > "$out/finished.txt"
