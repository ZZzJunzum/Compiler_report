#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?provide the Compiler_report project directory}" && pwd)
lock=$(realpath "${2:?provide the frozen development policy}")
output=$(realpath -m "$root/reproduction/${3:?provide a new session name}")
python="$root/policy/bin/python"
one=${FUSIONSCOPE_ONE_CPU:-24}
many=${FUSIONSCOPE_MANY_CPUS:-24-27}
cd "$root/bench"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir "$output"
cp "$lock" "$output/policy.json"
sha256sum "$root"/patches/*.patch > "$output/patches.sha256"
"$python" -m pip freeze > "$output/python.txt"
lscpu > "$output/host.txt"
read -r elements rows < <("$python" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["policy"])' "$lock")

for selection in "$one" "$many"; do
    cpu_count=$(taskset -c "$selection" "$python" -c 'import os; print(len(os.sched_getaffinity(0)))')
    mapfile -t caps < <(seq "$cpu_count")
    for architecture in convnext mobilenet; do
        if [[ "$architecture" == convnext ]]; then
            layers=(1 3)
        else
            layers=(5 10)
        fi
        for layer in "${layers[@]}"; do
            for batch in 1 2; do
                case_name="$architecture-$layer-b$batch"
                fixture="$root/assets/holdout/$case_name.npz"
                destination="$output/$selection/$case_name"
                expected=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["fixtures"][sys.argv[2]]["fixture_sha256"])' \
                    "$root/bench/docs/experiments/ispass2027-holdout.json" "$case_name")
                printf '%s  %s\n' "$expected" "$fixture" | sha256sum --check
                probe="$destination/probe"
                nice -n 12 taskset -c "$selection" "$python" -B -m fusionscope.ispass2027.measure \
                    --fixture "$fixture" --model "$architecture" --out "$probe" --probe
                target=$("$python" - "$probe/native.structure.json" <<'PY'
import json
import sys
from fusionscope.ispass2027.measure import choose_target
with open(sys.argv[1]) as f:
    print(choose_target(json.load(f), None))
PY
)
                for process in 0 1 2 3 4; do
                    nice -n 12 taskset -c "$selection" "$python" -B -m fusionscope.ispass2027.measure \
                        --fixture "$fixture" --model "$architecture" --target "$target" --caps "${caps[@]}" \
                        --policy "$elements" "$rows" --process-index "$process" --out "$destination/p$process"
                done
            done
        done
    done
done
mapfile -t measurements < <(find "$output" -name measurement.json | sort)
"$python" -B -m fusionscope.ispass2027.confirm "$output/policy.json" "$output/verdict.json" "${measurements[@]}"
