#!/usr/bin/env bash
set -euo pipefail
root=$1 session=$2 cores=$3
cd "$session/source"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$session/tmp" TORCH_HOME="$root/cache/torch-telemetry"
mkdir -p "$TMPDIR"
if [[ ! -s "$session/fixtures/manifest.json" ]]; then
    PYTHONPATH=. nice -n 12 taskset -c "$cores" "$root/telemetry-tools/bin/python" -B \
        scripts/export_cc_layout_inputs.py "$root/assets/cc-budget" "$session/fixtures"
fi
for case in shufflenetv2-x05 shufflenetv2-x05-logits efficientnet-b0-logits; do
    for process in 0 1 2 3 4; do
        if [[ ! -s "$session/$case/p$process/run.json" ]]; then
            nice -n 12 taskset -c "$cores" "$root/policy/bin/python" -B \
                -m fusionscope.cc2027.layout_inputs "$session" --assets "$root/assets/cc-budget" \
                --fixtures "$session/fixtures" --case "$case" --process "$process"
        fi
    done
done
"$root/policy/bin/python" -B -m fusionscope.cc2027.layout_inputs "$session" > "$session/expected.json"
date -Iseconds > "$session/finished.txt"
