#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
output="$root/reproduction/${2:?session name}"
cpus=${FUSIONSCOPE_REQUEST_CPUS:-24-27}
processes=${FUSIONSCOPE_PROCESSES:-7}
rounds=${FUSIONSCOPE_ROUNDS:-36}
warmup=${FUSIONSCOPE_WARMUP:-8}
input_dir=${FUSIONSCOPE_REQUEST_FIXTURES:-$root/assets/requests}
extra=()
if [[ ${FUSIONSCOPE_REQUEST_CONTROL_ALIASES:-0} == 1 ]]; then
    extra=(--request-controls)
fi
python="$root/stock/bin/python"
cd "$root/bench"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$root/reproduction"
mkdir "$output"
date -Iseconds > "$output/started.txt"
lscpu > "$output/host.txt"
"$python" - <<'PYENV' > "$output/python.txt"
from importlib.metadata import distributions
print("\n".join(sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in distributions())))
PYENV
cat /proc/loadavg > "$output/load-start.txt"
for fixture in "$input_dir"/*.npz; do
    name=$(basename "$fixture" .npz)
    model=${FUSIONSCOPE_BERT_REQUEST_MODEL:-bert-request}
    [[ "$name" != resnet18-* ]] || model=resnet18-request
    manifest="${fixture%.npz}.json"
    hash=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["fixture_sha256"])' "$manifest")
    printf '%s  %s\n' "$hash" "$fixture" | sha256sum --check
    cp "$manifest" "$output/$name.json"
    for ((index=0; index<processes; index++)); do
        nice -n 12 taskset -c "$cpus" "$python" -B -m fusionscope.ispass2027.measure \
            --model "$model" --fixture "$fixture" --rounds "$rounds" --warmup "$warmup" \
            --process-index "$index" --out "$output/$name/p$index" "${extra[@]}"
    done
    nice -n 12 taskset -c "$cpus" "$python" -B -m fusionscope.ispass2027.measure \
        --model "$model" --fixture "$fixture" --verify-only --dump-compiler --out "$output/$name/evidence"
done
"$python" -B -m fusionscope.ispass2027.request_results "$output" --processes "$processes"
date -Iseconds > "$output/finished.txt"
cat /proc/loadavg > "$output/load-end.txt"
