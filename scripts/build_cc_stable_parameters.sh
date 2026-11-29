#!/usr/bin/env bash
set -euo pipefail
project=$1 baseline=$2 variant=$3
[[ -s "$baseline/stability-finished.txt" && -s "$baseline/paired-finished.txt" ]]
mkdir -p "$variant"/{source,wheels,tmp,cache}
exec 9>"$baseline/cache/build.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_RELEASE=1 JAXLIB_RELEASE=1
export TMPDIR="$variant/tmp" PIP_CACHE_DIR="$variant/cache/pip"
if [[ ! -d "$variant/source/xla" ]]; then
    cp -a --reflink=auto "$baseline/source/xla" "$variant/source/xla"
fi
cp "$baseline/source/jax/.jax_configure.bazelrc" "$variant/baseline-jax-config.txt"
cd "$variant/source/xla"
if git apply --check "$variant/stable-computation-parameters.patch"; then
    git apply "$variant/stable-computation-parameters.patch"
else
    git apply --reverse --check "$variant/stable-computation-parameters.patch"
fi
sha256sum xla/backends/cpu/codegen/computation_kernel_emitter.cc > "$variant/emitter.sha256"
# Reuse compiled dependencies; the baseline XLA tree and its wheel are intact.
# build.py writes only its generated configuration in the JAX frontend tree.
cd "$baseline/source/jax"
"$project/policy/bin/python" -B build/build.py build --wheels=jaxlib \
    --bazel_path="$baseline/bin/bazel-7.7.0" --local_xla_path="$variant/source/xla" \
    --python_version=3.12 --output_path="$variant/wheels" \
    --bazel_startup_options="--output_user_root=$baseline/cache/bazel" \
    --bazel_options="--repository_cache=$baseline/cache/repository" \
    --bazel_options="--jobs=2" --bazel_options="--local_resources=cpu=2" \
    --bazel_options="--local_resources=memory=16384"
cp "$baseline/source/jax/.jax_configure.bazelrc" "$variant/variant-jax-config.txt"
cp "$variant/baseline-jax-config.txt" "$baseline/source/jax/.jax_configure.bazelrc"
"$project/policy/bin/python" -m venv "$variant/env"
"$variant/env/bin/python" -m pip install 'numpy==2.3.5' 'scipy==1.18.1' 'ml_dtypes==0.7.0' 'opt_einsum==3.4.0'
"$variant/env/bin/python" -m pip install --no-deps "$variant"/wheels/*.whl
"$variant/env/bin/python" -m pip install --no-deps "$baseline/source/jax"
sha256sum "$variant"/wheels/*.whl > "$variant/wheel.sha256"
"$variant/env/bin/python" -m pip freeze > "$variant/environment.txt"
date -Iseconds > "$variant/build-finished.txt"
