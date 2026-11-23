#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
: "${2:?session name}"
shift
cd "$root"
[[ $(hostname -s) == gpu003 ]]
local_python="$root/gpu-local/bin/python"
cuda=/usr/local/cuda-12.8
tools=/usr/local/cuda-13.1/bin
cudnn="$root/cuda-wheelhouse/nvidia_cudnn_cu12-9.8.0.87-py3-none-manylinux_2_27_x86_64.whl"
nvshmem="$root/cuda-wheelhouse/nvidia_nvshmem_cu12-3.2.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
printf '%s  %s\n' \
    d6b02cd0e3e24aa31d0193a8c39fec239354360d7d81055edddb69f35d53a4c8 "$cudnn" \
    e076957d5cc72e51061a04f2d46f55df477be53e8a55d0d621be08f7aefe1d00 "$nvshmem" | sha256sum --check
PIP_CACHE_DIR="$root/cache/pip" "$local_python" -m pip install --no-deps --no-index "$cudnn" "$nvshmem"
package_dir=$("$local_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export PATH="$cuda/bin:$PATH"
export LD_LIBRARY_PATH="$package_dir/nvidia/cudnn/lib:$package_dir/nvidia/nvshmem/lib:$cuda/lib64:$cuda/extras/CUPTI/lib64:/mnt/data2/fangerqi/egorecon/.venv/lib/python3.10/site-packages/nvidia/nccl/lib"
export FUSIONSCOPE_GPU_PYTHON="$local_python" FUSIONSCOPE_NSYS="$tools/nsys" FUSIONSCOPE_NCU="$tools/ncu"
exec "$local_python" -B "$root/bench/scripts/run_company_gpu.py" "$root" "$@"
