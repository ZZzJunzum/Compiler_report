#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?project directory}" && pwd)
session=${2:?session name}
school_submit="${FUSIONSCOPE_SCHOOL_SUBMIT:-/mnt/ssd/fangerqi/egorecon/scripts/submit_gpu.sh}"
test -x "$school_submit"
mkdir -p "$root"/{logs,reproduction,cache/pip}
test ! -e "$root/reproduction/$session"
export PIP_CACHE_DIR="$root/cache/pip"
python="${FUSIONSCOPE_SETUP_PYTHON:-$root/.venv/bin/python}"
if [[ ! -x "$root/gpu-replay/bin/python" ]]; then
    "$python" -m venv --without-pip "$root/gpu-replay"
fi
"$python" -m pip --python "$root/gpu-replay/bin/python" install --only-binary=:all: \
    pip==26.3 'jax[cuda12]==0.9.0.1' numpy==2.3.5 scipy==1.18.1 \
    ml_dtypes==0.7.0 opt_einsum==3.4.0 nvtx==0.2.13
for fixture in bert-b4-s16 bert-b4-s64 bert-b4-s128 resnet18-b1; do
    test -s "$root/assets/requests-replication/$fixture.npz"
    test -s "$root/assets/requests-replication/$fixture.json"
done
"$school_submit" 1 --parsable --output="$root/logs/$session-%j.log" \
    "$root/bench/scripts/run_cross_backend_gpu.sh" "$root" "$session"
