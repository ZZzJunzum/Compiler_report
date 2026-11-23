#!/usr/bin/env bash
#SBATCH --partition=batch_short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
session=${2:?session name}
timed_session=${3:-}
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    [[ $(hostname -s) == gpu003 && -n ${FUSIONSCOPE_COMPANY_LOCKED:-} && ${CUDA_VISIBLE_DEVICES:-} == "$FUSIONSCOPE_COMPANY_LOCKED" ]]
fi
: "${CUDA_VISIBLE_DEVICES:?A GPU allocation is required}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda
out="$root/reproduction/$session"
mkdir "$out"
mkdir "$out/tmp"
export TMPDIR="$out/tmp"
cd "$root/bench"
python=${FUSIONSCOPE_GPU_PYTHON:-$root/gpu-replay/bin/python}
{
    printf 'job=%s\n' "${SLURM_JOB_ID:-company-direct}"
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES"
    printf 'XLA_FLAGS=%s\n' "${XLA_FLAGS:-}"
    date -Iseconds
    printf 'LD_LIBRARY_PATH=%s\n' "${LD_LIBRARY_PATH:-}"
    nvidia-smi -L
    nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total,compute_cap,clocks.current.sm,clocks.current.memory --format=csv
    "$python" -m pip freeze
} > "$out/environment.txt"
"$python" - <<'PYGPU' > "$out/gpu-preflight.txt"
import jax
import jax.numpy as jnp

devices = jax.devices()
assert len(devices) == 1 and devices[0].platform == "gpu", devices
print(devices, jax.default_backend())
x = jax.device_put(jnp.ones((256, 256), dtype=jnp.float32), devices[0])
y = jax.jit(lambda z: z @ z)(x).block_until_ready()
assert y.devices() == {devices[0]} and float(y[0, 0]) == 256
PYGPU
profile_cases=(independent-64x128-k2 independent-1024x768-k8 independent-clipped-1536x640-k8 bert-attention-s64 resnet18-b1)
if [[ -n $timed_session ]]; then
    [[ $timed_session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
    cp "$root/reproduction/$timed_session/summary.json" "$out/summary.json"
    printf '%s\n' "$timed_session" > "$out/timing-source.txt"
    profile_cases=(bert-attention-s64 resnet18-b1)
else
    mapfile -t workloads < <("$python" -c 'from fusionscope.ispass2027.cross_backend import CASES; print(*CASES, sep="\n")')
    [[ ${#workloads[@]} -eq 11 ]]
    for case_name in "${workloads[@]}"; do
        for process in 0 1 2 3 4; do
            "$python" -B -m fusionscope.ispass2027.cross_backend --assets "$root/assets" --case "$case_name" \
                --process "$process" --out "$out/timing/$case_name/p$process"
        done
    done
    "$python" -B -m fusionscope.ispass2027.cross_backend --out "$out" --summarize 5
fi

nsys_tool=${FUSIONSCOPE_NSYS:-$(command -v nsys || true)}
ncu_tool=${FUSIONSCOPE_NCU:-$(command -v ncu || true)}
mkdir "$out/profiles"
if [[ -x "$nsys_tool" ]]; then
    "$nsys_tool" --version > "$out/profiles/nsys-version.txt"
    for case_name in "${profile_cases[@]}"; do
        mapfile -t valid < <("$python" - "$out/summary.json" "$case_name" <<'PYVALID'
import json
import sys
from pathlib import Path
section = json.loads(Path(sys.argv[1]).read_text())[sys.argv[2]]
for key in ("V0", "S", "J", "G"):
    if "latency_ns" in section["variants"].get(key, {}):
        print(key)
PYVALID
)
        for key in "${valid[@]}"; do
            dest="$out/profiles/$case_name/$key"
            mkdir -p "$dest"
            if "$nsys_tool" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
                --cuda-graph-trace=node \
                --capture-range=nvtx --nvtx-capture=capture@fusionscope --capture-range-end=stop \
                --output "$dest/trace" "$python" -B -m fusionscope.ispass2027.cross_backend \
                --assets "$root/assets" --case "$case_name" --profile "$key" --rounds 10 \
                --out "$dest/validation" > "$dest/nsys.log" 2>&1 &&
                "$nsys_tool" export --type sqlite --output "$dest/trace.sqlite" "$dest/trace.nsys-rep" \
                >> "$dest/nsys.log" 2>&1 &&
                "$python" -B -m fusionscope.ispass2027.cuda_trace "$dest/trace.sqlite" --calls 10 \
                > "$dest/summary.json" 2>> "$dest/nsys.log"; then
                printf 'complete\n' > "$dest/status.txt"
            else
                printf 'failed, see nsys.log\n' > "$dest/status.txt"
            fi
        done
    done
else
    printf 'Nsight Systems executable unavailable\n' > "$out/profiles/nsys-status.txt"
fi

if [[ -n $timed_session ]]; then
    printf 'See source timing session for Nsight Compute\n' > "$out/profiles/ncu-status.txt"
elif [[ -x "$ncu_tool" ]]; then
    "$ncu_tool" --version > "$out/profiles/ncu-version.txt"
    for case_name in independent-1024x768-k8 bert-attention-s64; do
        for key in S J; do
            if ! "$python" -c 'import json,sys; sys.exit(int("latency_ns" not in json.load(open(sys.argv[1]))[sys.argv[2]]["variants"][sys.argv[3]]))' "$out/summary.json" "$case_name" "$key"; then
                continue
            fi
            dest="$out/profiles/$case_name/$key/traffic"
            mkdir -p "$dest"
            if "$ncu_tool" --nvtx --nvtx-include 'fusionscope@request/' --target-processes all \
                --metrics dram__bytes_read.sum,dram__bytes_write.sum --csv --log-file "$dest/metrics.csv" \
                "$python" -B -m fusionscope.ispass2027.cross_backend --assets "$root/assets" \
                --case "$case_name" --profile "$key" --rounds 1 --out "$dest/validation" \
                > "$dest/ncu.log" 2>&1; then
                printf 'complete, review metric coverage\n' > "$dest/status.txt"
            else
                printf 'failed, see ncu.log and metrics.csv\n' > "$dest/status.txt"
            fi
        done
    done
else
    printf 'Nsight Compute executable unavailable\n' > "$out/profiles/ncu-status.txt"
fi
date -Iseconds > "$out/finished.txt"
