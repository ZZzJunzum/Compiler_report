#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
session=${2:?session name}
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
out="$root/reproduction/$session"
assets=${FUSIONSCOPE_TELEMETRY_ASSETS:-$root/assets/telemetry/fixtures}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
backend=cpu
python=${FUSIONSCOPE_STOCK_PYTHON:-$root/stock/bin/python}
bind=(nice -n 12 taskset -c "${FUSIONSCOPE_MATCHED_CPUS:-20-23}")
if [[ -n ${SLURM_JOB_ID:-} ]] || [[ $(hostname -s) == gpu003 && -n ${FUSIONSCOPE_COMPANY_LOCKED:-} && ${CUDA_VISIBLE_DEVICES:-} == "$FUSIONSCOPE_COMPANY_LOCKED" ]]; then
    : "${CUDA_VISIBLE_DEVICES:?Allocated GPU required}"
    backend=gpu
    python=${FUSIONSCOPE_GPU_PYTHON:-$root/gpu-replay/bin/python}
    bind=()
    export JAX_PLATFORMS=cuda
else
    export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
fi
mkdir "$out"
mkdir "$out/tmp"
export TMPDIR="$out/tmp"
cd "$root/bench"
extra=()
if [[ ${FUSIONSCOPE_TELEMETRY_COMPACT:-0} == 1 ]]; then
    extra+=(--compact)
fi
{
    date -Iseconds
    printf 'backend=%s\nvisible=%s\nallocation=%s\n' "$backend" "$CUDA_VISIBLE_DEVICES" "${SLURM_JOB_ID:-direct}"
    lscpu
    cat /proc/loadavg
    if [[ "$backend" == gpu ]]; then
        nvidia-smi --query-gpu=uuid,name,driver_version,compute_cap --format=csv
    fi
    "$python" -V
} > "$out/environment.txt"

for model in squeezenet11 mobilenetv2; do
    for index in 0 1 2; do
        "${bind[@]}" "$python" -B -m fusionscope.ispass2027.telemetry_benchmark --assets "$assets" \
            --backend "$backend" --model "$model" --process "$index" --out "$out/$model/p$index" "${extra[@]}"
    done
done
"$python" -B -m fusionscope.ispass2027.telemetry_benchmark --out "$out" --summarize 3
cat /proc/loadavg > "$out/load-end.txt"
date -Iseconds > "$out/finished.txt"
