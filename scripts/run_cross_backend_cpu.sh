#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
session=${2:?session name}
affinity=${FUSIONSCOPE_MATCHED_CPUS:-20-23}
python=${FUSIONSCOPE_STOCK_PYTHON:-$root/stock/bin/python}
out="$root/reproduction/$session"
mkdir "$out"
cd "$root/bench"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
{
    date -Iseconds
    lscpu
    "$python" - <<'PYENV'
from importlib.metadata import distributions
print("\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions())))
PYENV
} > "$out/environment.txt"
mapfile -t workloads < <("$python" -c 'from fusionscope.ispass2027.cross_backend import CASES; print(*CASES, sep="\n")')
[[ ${#workloads[@]} -eq 11 ]]
for case_name in "${workloads[@]}"; do
    for process in 0 1 2 3 4; do
        nice -n 12 taskset -c "$affinity" "$python" -B -m fusionscope.ispass2027.cross_backend \
            --backend cpu --assets "$root/assets" --case "$case_name" --process "$process" \
            --out "$out/timing/$case_name/p$process"
    done
done
"$python" -B -m fusionscope.ispass2027.cross_backend --out "$out" --summarize 5
date -Iseconds > "$out/finished.txt"
