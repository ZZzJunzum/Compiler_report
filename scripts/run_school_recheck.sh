#!/usr/bin/env bash
set -euo pipefail
root=$(cd "${1:?project directory}" && pwd)
session=${2:?session name}
cpus=${FUSIONSCOPE_MANY_CPUS:-20-23}
one=${FUSIONSCOPE_ONE_CPU:-20}
request_cpus=${FUSIONSCOPE_REQUEST_CPUS:-20-22}
cd "$root"
mkdir -p logs reproduction
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
mpstat -P ALL 5 > "logs/$session-cpu.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
FUSIONSCOPE_REQUEST_CPUS="$request_cpus" FUSIONSCOPE_PROCESSES=7 FUSIONSCOPE_ROUNDS=48 FUSIONSCOPE_WARMUP=10 \
    FUSIONSCOPE_REQUEST_CONTROL_ALIASES=1 FUSIONSCOPE_REQUEST_FIXTURES="$root/assets/requests-replication" \
    bash bench/scripts/run_request_benchmark.sh "$root" "$session-full-requests"
FUSIONSCOPE_ONE_CPU="$one" FUSIONSCOPE_MANY_CPUS="$cpus" FUSIONSCOPE_PROCESSES=5 FUSIONSCOPE_ROUNDS=36 FUSIONSCOPE_WARMUP=10 \
    bash bench/scripts/run_partition_confirmation.sh "$root" \
    reproduction/ispass-20261123-confirmation/policy.json "$session-confirmation"
