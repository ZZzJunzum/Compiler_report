#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?provide the Compiler_report project directory}" && pwd)
output=$(realpath -m "$root/reproduction/${2:?provide a new session name}")
python="$root/patched/bin/python"
case_dir="$root/assets"
cd "$root/bench"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir "$output"
sha256sum "$root"/patches/*.patch > "$output/patches.sha256"
"$python" -m pip freeze > "$output/python.txt"
uname -a > "$output/host.txt"
lscpu >> "$output/host.txt"

for selection in 24 24-27; do
    if [[ "$selection" == 24 ]]; then
        caps=(1)
    else
        caps=(1 2 3 4)
    fi
    for process in 0 1 2 3 4; do
        for case in two_sites_small two_sites_large large_work t_E1_chain resnet18 bert_tiny; do
            target=convert_reduce_fusion
            workload=(--case "$case")
            case "$case" in
                resnet18)
                    target=bitcast_reduce_fusion
                    workload=(--fixture "$case_dir/resnet18-layer1.0-dog.npz")
                    ;;
                bert_tiny)
                    target=bitcast_reduce_fusion
                    workload=(--fixture "$case_dir/bert-tiny-b4-s64.npz" --model bert)
                    ;;
            esac
            nice -n 12 taskset -c "$selection" "$python" -B -m fusionscope.ispass2027.measure \
                "${workload[@]}" --target "$target" --caps "${caps[@]}" --process-index "$process" \
                --out "$output/$selection/$case/p$process"
        done
    done
done
mapfile -t measurements < <(find "$output" -name measurement.json | sort)
"$python" -B -m fusionscope.ispass2027.calibrate "$output/policy.json" "${measurements[@]}"
