#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
session=${2:?session}
[[ $session =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
cd "$root"
envdir="$root/service-cuda"
mkdir -p "$root/cache/pip"
export PIP_CACHE_DIR="$root/cache/pip"
base="$root/.venv/bin/python"
if [[ ! -x "$envdir/bin/python" ]]; then
    "$base" -m venv --without-pip "$envdir"
fi
"$base" -m pip --python "$envdir/bin/python" install --no-index --find-links "$root/cuda-min-wheels" \
    --find-links "$root/portable-wheelhouse" --find-links "$root/wheels" \
    jax==0.9.0.1 jaxlib==0.9.0.1 jax-cuda12-plugin==0.9.0.1 jax-cuda12-pjrt==0.9.0.1 \
    numpy==2.3.5 nvtx==0.2.13
# Use cluster CUDA for cuBLAS, cuFFT, cuSolver and the runtime libraries.
"$base" -m pip --python "$envdir/bin/python" install --no-deps --no-index \
    --find-links "$root/cuda-min-wheels" nvidia-cudnn-cu12==9.8.0.87 nvidia-nvshmem-cu12==3.2.5
site=$("$envdir/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
cuda=${FUSIONSCOPE_CUDA_ROOT:-/mnt/ssd/fangerqi/egorecon/tools/cuda128}
nccl=${FUSIONSCOPE_NCCL_LIB:-/mnt/ssd/fangerqi/egorecon/.venv/lib/python3.12/site-packages/nvidia/nccl/lib}
export FUSIONSCOPE_GPU_PYTHON="$envdir/bin/python"
export PATH="$cuda/bin:$PATH"
export LD_LIBRARY_PATH="$site/nvidia/cudnn/lib:$site/nvidia/nvshmem/lib:$cuda/lib64:$cuda/lib:$cuda/extras/CUPTI/lib64:$nccl${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec /mnt/ssd/fangerqi/egorecon/scripts/submit_gpu.sh 1 --parsable \
    --output="$root/logs/$session-%j.log" "$root/bench/scripts/run_service_budget.sh" "$root" "$session"
