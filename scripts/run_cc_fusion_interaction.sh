#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project path}" && pwd)
session=${2:?session name}
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
cores=${FUSIONSCOPE_MANY_CPUS:-24-27}
out="$root/reproduction/$session"
mkdir "$out" "$out/tmp"
export TMPDIR="$out/tmp"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$root/bench"
python="$root/policy/bin/python"
{
    date -Iseconds
    uname -sr
    lscpu
    printf 'affinity=%s\n' "$cores"
    sha256sum fusionscope/cc2027/fusion_interaction.py
    "$python" -c 'from pathlib import Path; import jaxlib; print(Path(jaxlib.__file__).parent / "libjax_common.so")' | xargs -r sha256sum
    cat /proc/loadavg
} > "$out/environment.txt"
mapfile -t cases < <("$python" -c 'from fusionscope.cc2027.fusion_interaction import CASES; print(*CASES, sep="\n")')
[[ ${#cases[@]} == 3 ]]
for name in "${cases[@]}"; do
    nice -n 12 taskset -c "$cores" "$python" -B -m fusionscope.cc2027.fusion_interaction --case "$name" --audit --out "$out/audit/$name"
done
for i in {0..8}; do
    for name in "${cases[@]}"; do
        nice -n 12 taskset -c "$cores" "$python" -B -m fusionscope.cc2027.fusion_interaction --case "$name" --process "$i" --out "$out/timing/$name/p$i"
    done
done
"$python" -B -m fusionscope.cc2027.fusion_interaction --out "$out" > "$out/summary.json"
cat /proc/loadavg > "$out/load-end.txt"
date -Iseconds > "$out/finished.txt"
