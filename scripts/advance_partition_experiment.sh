#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?provide the project directory}" && pwd)
build_pid=${2:?provide the first build process ID}
stamp=${3:?provide a new session name}
cd "$root"
exec 9>"$root/cache/partition-experiment.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
export PIP_CACHE_DIR="$root/cache/pip"
while kill -0 "$build_pid" 2>/dev/null; do
    sleep 10
done

install_wheel() {
    local env_dir=$1
    shift
    if [[ "$#" != 1 || ! -f "$1" ]]; then
        printf 'Expected exactly one jaxlib wheel for %s\n' "$env_dir" >&2
        return 1
    fi
    python3 -m venv --without-pip "$env_dir"
    nice -n 12 taskset -c 28-31 "$root/.venv/bin/python" -m pip --python "$env_dir/bin/python" install \
        pip jax==0.9.0.1 numpy==2.3.5 psutil==7.2.1
    nice -n 12 taskset -c 28-31 "$env_dir/bin/python" -m pip install --force-reinstall --no-deps "$1"
    "$env_dir/bin/python" -c 'import jax, jaxlib; print("JAX:", jax.__version__, "jaxlib:", jaxlib.__version__)'
}

install_wheel "$root/patched" "$root"/wheels/jaxlib-*.whl
cd "$root/bench"
nice -n 12 taskset -c 24-27 "$root/patched/bin/python" -B -m fusionscope.ispass2027.measure \
    --case large_work --target convert_reduce_fusion --caps 1 2 4 --dump-compiler \
    --out "$root/reproduction/$stamp-intervention-smoke"
"$root/patched/bin/python" -B -m fusionscope.ispass2027.compiler_audit \
    "$root/reproduction/$stamp-intervention-smoke"
bash "$root/bench/scripts/run_partition_development.sh" "$root" "$stamp-development"
nice -n 12 taskset -c 28-31 env FUSIONSCOPE_BUILD_JOBS=4 FUSIONSCOPE_BUILD_POLICY=1 \
    bash "$root/bench/scripts/build_partition_xla.sh" "$root" > "$root/logs/build-policy-$stamp.log" 2>&1
install_wheel "$root/policy" "$root"/wheels/1/jaxlib-*.whl
bash "$root/bench/scripts/run_partition_confirmation.sh" \
    "$root" "$root/reproduction/$stamp-development/policy.json" "$stamp-confirmation"
