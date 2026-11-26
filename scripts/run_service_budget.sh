#!/usr/bin/env bash
#SBATCH --partition=batch_short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
session=${2:?session name}
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
out="$root/reproduction/$session"
mkdir "$out"
mkdir "$out/tmp"
export TMPDIR="$out/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:-}"
if [[ -n ${SLURM_JOB_ID:-} ]] || [[ $(hostname -s) == gpu003 && -n ${FUSIONSCOPE_COMPANY_LOCKED:-} && ${CUDA_VISIBLE_DEVICES:-} == "$FUSIONSCOPE_COMPANY_LOCKED" ]]; then
    : "${CUDA_VISIBLE_DEVICES:?Allocated GPU required}"
    export JAX_PLATFORMS=cuda
    python=${FUSIONSCOPE_GPU_PYTHON:-$root/gpu-replay/bin/python}
    backend=gpu
    bind=()
else
    export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
    python=${FUSIONSCOPE_STOCK_PYTHON:-$root/stock/bin/python}
    backend=cpu
    bind=(nice -n 10 taskset -c "${FUSIONSCOPE_MATCHED_CPUS:-24-27}")
fi
cd "$root/bench"
{
    date -Iseconds
    lscpu
    "$python" -c 'from importlib.metadata import version; print(*(f"{p}=={version(p)}" for p in ("jax", "jaxlib", "numpy")), sep="\n")'
    cat /proc/loadavg
    if [[ "$backend" == gpu ]]; then nvidia-smi -L; fi
} > "$out/environment.txt"
run=("$python" -B -m fusionscope.ispass2027.service_budget --assets "$root/assets" --backend "$backend")
if [[ "$backend" == gpu ]]; then
    nsys=${FUSIONSCOPE_NSYS:-$(command -v nsys || true)}
    if [[ -x "$nsys" ]]; then
        for variant in S J C; do
            dest="$out/profiles/$variant"
            mkdir -p "$dest"
            if "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
                --capture-range=nvtx --nvtx-capture=capture@fusionscope --capture-range-end=stop \
                --output "$dest/trace" "${run[@]}" --case bert-attention-s64 --profile "$variant" \
                --out "$dest/validation" > "$dest/nsys.log" 2>&1 &&
                "$nsys" export --type sqlite --output "$dest/trace.sqlite" "$dest/trace.nsys-rep" >> "$dest/nsys.log" 2>&1; then
                printf 'complete\n' > "$dest/status.txt"
            else
                printf 'unavailable, see nsys.log\n' > "$dest/status.txt"
            fi
        done
        "$python" -B -m fusionscope.ispass2027.cuda_accounting "$out/profiles" > "$out/host-path.json"
    fi
fi
for process in 0 1 2; do
    for case in squeezenet11 bert-attention-s64; do
        "${bind[@]}" "${run[@]}" --case "$case" --process "$process" --out "$out/$case/p$process"
    done
done
"$python" -B -m fusionscope.ispass2027.service_budget --out "$out" --summarize 3 > "$out/summary.json"
date -Iseconds > "$out/finished.txt"
