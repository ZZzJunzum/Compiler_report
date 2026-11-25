#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project path}" && pwd)
session=${2:?session name}
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
cores=${FUSIONSCOPE_MANY_CPUS:-24-27}
out="$root/reproduction/$session"
mkdir "$out"
mkdir "$out/tmp"
export TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$root/bench"
python="$root/policy/bin/python"
{
    date -Iseconds
    uname -sr
    lscpu
    printf 'affinity=%s\n' "$cores"
    sha256sum fusionscope/cc2027/partition_probe.py
    "$python" -c 'from pathlib import Path; import jaxlib; print(Path(jaxlib.__file__).parent / "libjax_common.so")' | xargs -r sha256sum
    cat /proc/loadavg
} > "$out/environment.txt"
mapfile -t cases < <("$python" -c 'from fusionscope.cc2027.partition_probe import MODEL_CASES; print(*MODEL_CASES, sep="\n")')
[[ ${#cases[@]} == 7 ]]
for run in 0 1 2 3 4; do
    for model in "${cases[@]}"; do
        nice -n 12 taskset -c "$cores" "$python" -B -m fusionscope.cc2027.partition_probe \
            --assets "$root/assets" --case "$model" --process "$run" --rounds 64 --warmup 12 \
            --out "$out/timing/$model/p$run"
    done
done
for model in "${cases[@]}"; do
    nice -n 12 taskset -c "$cores" "$python" -B -m fusionscope.cc2027.partition_probe \
        --assets "$root/assets" --case "$model" --audit --out "$out/audit/$model"
done
cat /proc/loadavg > "$out/load-end.txt"
date -Iseconds > "$out/finished.txt"
