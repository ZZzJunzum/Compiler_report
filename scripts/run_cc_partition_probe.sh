#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?project directory}" && pwd)
session=${2:?session name}
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
one=${FUSIONSCOPE_ONE_CPU:-20}
four=${FUSIONSCOPE_MANY_CPUS:-20-23}
python="$root/policy/bin/python"
out="$root/reproduction/$session"
mkdir "$out"
mkdir "$out/tmp"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$out/tmp"
cd "$root/bench"
{
    date -Iseconds
    uname -sr
    lscpu
    printf 'affinities=%s %s\n' "$one" "$four"
    "$python" -V
    sha256sum fusionscope/cc2027/partition_probe.py "$root"/patches/*.patch
    "$python" -c 'from pathlib import Path; import jaxlib; print(Path(jaxlib.__file__).parent / "libjax_common.so")' | xargs -r sha256sum
    cat /proc/loadavg
} > "$out/environment.txt"
mapfile -t cases < <("$python" -c 'from fusionscope.cc2027.partition_probe import CASES; print(*CASES, sep="\n")')
[[ ${#cases[@]} -eq 12 ]]
for affinity in one four; do
    mask="$one"
    [[ "$affinity" == four ]] && mask="$four"
    for process in 0 1 2 3 4; do
        for case_name in "${cases[@]}"; do
            nice -n 12 taskset -c "$mask" "$python" -B -m fusionscope.cc2027.partition_probe \
                --case "$case_name" --process "$process" --out "$out/$affinity/$case_name/p$process"
        done
    done
done
"$python" -B -m fusionscope.cc2027.partition_probe --out "$out" --summarize 5
date -Iseconds > "$out/timing-finished.txt"
for affinity in one four; do
    mask="$one"
    [[ "$affinity" == four ]] && mask="$four"
    for case_name in "${cases[@]}"; do
        nice -n 12 taskset -c "$mask" "$python" -B -m fusionscope.cc2027.partition_probe \
            --case "$case_name" --audit --out "$out/audit/$affinity/$case_name"
    done
done
cat /proc/loadavg > "$out/load-end.txt"
date -Iseconds > "$out/finished.txt"
