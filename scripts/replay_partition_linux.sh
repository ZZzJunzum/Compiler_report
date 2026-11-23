#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=${FUSIONSCOPE_PYTHON:-python3.12}
mode=${1:-verify}
case "$mode" in
    verify|smoke|benchmark|grouping) ;;
    *) printf '%s\n' 'Usage: bash replay_partition_linux.sh {verify|smoke|benchmark|grouping} [session]' >&2; exit 2 ;;
esac
sha256sum --quiet --check SHA256SUMS
"$python" - <<'PY'
import os
import platform
import sys
if (platform.system(), platform.machine(), sys.version_info[:2]) != ("Linux", "x86_64", (3, 12)):
    sys.exit("Requires Linux x86_64 and Python 3.12")
if tuple(map(int, platform.libc_ver()[1].split(".")[:2])) < (2, 28):
    sys.exit("Requires glibc 2.28 or newer")
if len(os.sched_getaffinity(0)) < 4:
    sys.exit("Four allowed logical CPU IDs are needed for the matched replay")
PY
[[ "$mode" != verify ]] || exit 0

install() {
    local name=$1 wheel_dir=$2
    local -a wheel=("$root/$wheel_dir"/jaxlib-*.whl)
    test "${#wheel[@]}" -eq 1 && test -f "${wheel[0]}"
    local marker="$root/$name/.fusionscope-installed"
    local expected
    expected=$(sha256sum "${wheel[0]}" | cut -d ' ' -f 1)
    if [[ -r "$marker" && $(cat "$marker") == "$expected" && -x "$root/$name/bin/python" ]]; then
        return 0
    fi
    "$python" -m venv --without-pip "$root/$name"
    local -a pip_wheel=("$root/wheelhouse"/pip-*.whl)
    local -a pip=(env "PYTHONPATH=${pip_wheel[0]}" "$root/$name/bin/python" -m pip)
    "${pip[@]}" install --no-index --find-links "$root/wheelhouse" pip==26.3 jax==0.9.0.1 numpy==2.3.5 scipy==1.18.1 ml_dtypes==0.7.0 opt_einsum==3.4.0 psutil==7.2.1
    if [[ "$name" != stock ]]; then
        "${pip[@]}" install --no-index --force-reinstall --no-deps "${wheel[0]}"
    fi
    printf '%s\n' "$expected" > "$marker"
}

mkdir -p reproduction
install stock wheelhouse
install policy wheels/policy
if [[ -n ${FUSIONSCOPE_ONE_CPU:-} && -n ${FUSIONSCOPE_MANY_CPUS:-} ]]; then
    one=$FUSIONSCOPE_ONE_CPU
    many=$FUSIONSCOPE_MANY_CPUS
else
    read -r one many < <("$python" - <<'PY'
import os
from pathlib import Path
cpus = []
cores = set()
for cpu in sorted(os.sched_getaffinity(0)):
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    names = ("physical_package_id", "core_id")
    key = tuple((topology / name).read_text().strip() for name in names)
    if key not in cores:
        cores.add(key)
        cpus.append(cpu)
if len(cpus) < 4:
    raise SystemExit("Set FUSIONSCOPE_ONE_CPU and FUSIONSCOPE_MANY_CPUS explicitly for SMT")
print(cpus[0], ",".join(map(str, cpus[:4])))
PY
)
    one=${FUSIONSCOPE_ONE_CPU:-$one}
    many=${FUSIONSCOPE_MANY_CPUS:-$many}
fi
request_cpus=${FUSIONSCOPE_REQUEST_CPUS:-$(taskset -c "$many" "$python" -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:3])))')}
session=${2:-$(date +%Y%m%d-%H%M%S)}
if [[ "$mode" == smoke ]]; then
    cd bench
    target="$root/reproduction/$session-smoke"
    taskset -c "$many" "$root/policy/bin/python" -B -m fusionscope.ispass2027.measure \
        --model mobilenet --fixture "$root/assets/holdout/mobilenet-5-b1.npz" --out "$target/probe" --probe
    fusion=$("$root/policy/bin/python" - "$target/probe/native.structure.json" <<'PY'
import json
import sys
from fusionscope.ispass2027.measure import choose_target
with open(sys.argv[1]) as stream:
    print(choose_target(json.load(stream), None))
PY
)
    taskset -c "$many" "$root/policy/bin/python" -B -m fusionscope.ispass2027.measure \
        --model mobilenet --fixture "$root/assets/holdout/mobilenet-5-b1.npz" --target "$fusion" \
        --caps 1 --verify-only --out "$target/mobile"
    taskset -c "$many" "$root/stock/bin/python" -B -m fusionscope.ispass2027.measure \
        --model bert-request --fixture "$root/assets/requests/bert-b4-s64.npz" \
        --verify-only --out "$target/bert-request"
    exit 0
fi
if [[ "$mode" == grouping ]]; then
    export FUSIONSCOPE_ONE_CPU="$one" FUSIONSCOPE_MANY_CPUS="$many"
    bash bench/scripts/run_grouping_benchmark.sh "$root" "$session-grouped"
    FUSIONSCOPE_GROUPING_PANEL=confirmation FUSIONSCOPE_ROUNDS=36 \
        bash bench/scripts/run_grouping_benchmark.sh "$root" "$session-grouped-holdout"
    fixture_dir="$root/reproduction/$session-attention-fixtures"
    mkdir "$fixture_dir"
    for length in 16 64 128; do
        for ext in npz json; do
            ln -s "$root/assets/requests-replication/bert-b4-s$length.$ext" "$fixture_dir/"
        done
    done
    FUSIONSCOPE_REQUEST_CPUS="$request_cpus" FUSIONSCOPE_PROCESSES=5 FUSIONSCOPE_ROUNDS=36 \
        FUSIONSCOPE_REQUEST_CONTROL_ALIASES=1 FUSIONSCOPE_BERT_REQUEST_MODEL=bert-attention \
        FUSIONSCOPE_REQUEST_FIXTURES="$fixture_dir" \
        bash bench/scripts/run_request_benchmark.sh "$root" "$session-bert-attention"
    exit 0
fi
FUSIONSCOPE_ONE_CPU="$one" FUSIONSCOPE_MANY_CPUS="$many" \
    FUSIONSCOPE_PROCESSES=9 FUSIONSCOPE_ROUNDS=48 FUSIONSCOPE_WARMUP=12 \
    bash bench/scripts/run_partition_confirmation.sh "$root" "$root/frozen-policy.json" "$session-confirmation"
FUSIONSCOPE_REQUEST_CPUS="$request_cpus" FUSIONSCOPE_PROCESSES=5 FUSIONSCOPE_ROUNDS=36 FUSIONSCOPE_WARMUP=8 \
    bash bench/scripts/run_request_benchmark.sh "$root" "$session-full-requests"
FUSIONSCOPE_REQUEST_CPUS="$request_cpus" FUSIONSCOPE_PROCESSES=7 FUSIONSCOPE_ROUNDS=48 FUSIONSCOPE_WARMUP=10 \
    FUSIONSCOPE_REQUEST_CONTROL_ALIASES=1 FUSIONSCOPE_REQUEST_FIXTURES="$root/assets/requests-replication" \
    bash bench/scripts/run_request_benchmark.sh "$root" "$session-full-requests-replication"
FUSIONSCOPE_ONE_CPU="$one" FUSIONSCOPE_MANY_CPUS="$many" \
    bash bench/scripts/run_partition_mechanism.sh "$root" "$session-mechanism"
