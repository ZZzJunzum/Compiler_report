#!/usr/bin/env bash
set -euo pipefail
project=$1
session=$2
mkdir -p "$session"/{source,bin,cache,tmp,wheels}
exec 9>"$session/cache/build.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_RELEASE=1 JAXLIB_RELEASE=1
export TMPDIR="$session/tmp" PIP_CACHE_DIR="$session/cache/pip"
cd "$session"
printf '%s  %s\n' \
  f7e5080c97c1aaffb490a17d174cb59a83dd037800d9c41d309287bebd15b0b8 jax-v0.8.2.tar.gz \
  b0420fdca3789e659e314cae7ee38d1f13c613c458c00376a9d44dde51740d7f xla-913ae2e.tar.gz | sha256sum --check
if [[ ! -d source/jax ]]; then
    mkdir source/jax
    tar xzf jax-v0.8.2.tar.gz --strip-components=1 -C source/jax
fi
if [[ ! -d source/xla ]]; then
    mkdir source/xla
    tar xzf xla-913ae2e.tar.gz --strip-components=1 -C source/xla
fi
cd "$session/source/xla"
if git apply --check "$session/fusion-partition-cap.patch"; then
    git apply "$session/fusion-partition-cap.patch"
else
    git apply --reverse --check "$session/fusion-partition-cap.patch"
fi
cd "$session"
sha256sum fusion-partition-cap.patch source/xla/xla/service/cpu/parallel_task_assignment.cc > patch-applied.sha256
if [[ ! -s bin/bazel-7.7.0 ]]; then
    curl -fL --retry 3 --connect-timeout 15 --max-time 300 \
        https://releases.bazel.build/7.7.0/release/bazel-7.7.0-linux-x86_64 -o bin/bazel-7.7.0
fi
printf '%s  %s\n' fe7e799cbc9140f986b063e06800a3d4c790525075c877d00a7112669824acbf bin/bazel-7.7.0 | sha256sum --check
chmod u+x bin/bazel-7.7.0
cd "$session/source/jax"
# Linux x86_64 uses this release's upstream hermetic Clang toolchain by default.
# It is downloaded into the private Bazel cache; no system compiler is changed.
"$project/policy/bin/python" -B build/build.py build --wheels=jaxlib \
    --bazel_path="$session/bin/bazel-7.7.0" --local_xla_path="$session/source/xla" \
    --python_version=3.12 --output_path="$session/wheels" \
    --bazel_startup_options="--output_user_root=$session/cache/bazel" \
    --bazel_options="--repository_cache=$session/cache/repository" \
    --bazel_options="--jobs=2" --bazel_options="--local_resources=cpu=2" \
    --bazel_options="--local_resources=memory=16384"
cd "$session"
sha256sum wheels/*.whl > wheel.sha256
"$project/policy/bin/python" -m venv "$session/env"
"$session/env/bin/python" -m pip install --cache-dir "$PIP_CACHE_DIR" \
    'jax==0.8.2' "$session"/wheels/*.whl
"$session/env/bin/python" -m pip freeze > environment.txt
date -Iseconds > build-finished.txt
