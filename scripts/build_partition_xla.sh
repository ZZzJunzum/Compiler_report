#!/usr/bin/env bash
set -euo pipefail

root=$(cd "${1:?provide the Compiler_report project directory}" && pwd)
jobs=${FUSIONSCOPE_BUILD_JOBS:-2}
jax_tag=jax-v0.9.0.1
xla_revision=bb760b047bdbfeff962f0366ad5cc782c98657e0
bazel_version=7.7.0
jax_src="$root/source/$jax_tag"
xla_src="$root/source/xla-$xla_revision"
bazel="$root/bin/bazel-$bazel_version"
mkdir -p "$root"/{source,bin,wheels,cache,tmp}
exec 9>"$root/cache/xla-build.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES=""
export JAX_PLATFORMS=cpu
export JAX_RELEASE=1 JAXLIB_RELEASE=1
export PIP_CACHE_DIR="$root/cache/pip" TMPDIR="$root/tmp"

download() {
    local url=$1 file=$2
    if [[ ! -s "$file" ]]; then
        curl -fL --retry 3 --max-time 300 "$url" -o "$file.partial"
        mv "$file.partial" "$file"
    fi
}

unpack() {
    local file=$1 destination=$2
    if [[ ! -d "$destination" ]]; then
        mkdir -p "$destination.partial"
        tar -xzf "$file" --strip-components=1 -C "$destination.partial"
        mv "$destination.partial" "$destination"
    fi
}

cd "$root/source"
download "https://codeload.github.com/jax-ml/jax/tar.gz/refs/tags/$jax_tag" "$jax_tag.tar.gz"
download "https://api.github.com/repos/openxla/xla/tarball/$xla_revision" "xla-$xla_revision.tar.gz"
printf '%s  %s\n' 76a3e1d5118e7bd6e5f275818a0ef0440407d8e946068590ed03c84b93383f0b "xla-$xla_revision.tar.gz" | sha256sum --check
unpack "$jax_tag.tar.gz" "$jax_src"
unpack "xla-$xla_revision.tar.gz" "$xla_src"
download "https://releases.bazel.build/$bazel_version/release/bazel-$bazel_version-linux-x86_64" "$bazel"
printf '%s  %s\n' fe7e799cbc9140f986b063e06800a3d4c790525075c877d00a7112669824acbf "$bazel" | sha256sum --check
chmod u+x "$bazel"
patch="$root/patches/fusion-partition-cap.patch"
policy="$root/patches/fusion-partition-policy.patch"
cd "$xla_src"
if [[ -f "$policy" ]] && git apply --reverse --check "$policy" 2>/dev/null; then
    git apply --reverse "$policy"
fi
if git apply --check "$patch"; then
    git apply "$patch"
else
    git apply --reverse --check "$patch"
fi
sha256sum "$patch"
if [[ ${FUSIONSCOPE_BUILD_POLICY:-0} == 1 ]]; then
    git apply --check "$policy"
    git apply "$policy"
    sha256sum "$policy"
fi
output_path="$root/wheels/${FUSIONSCOPE_BUILD_POLICY:-0}"
mkdir -p "$output_path"
cd "$jax_src"
"$root/.venv/bin/python" build/build.py build --wheels=jaxlib \
    --bazel_path="$bazel" --local_xla_path="$xla_src" \
    --python_version=3.12 --output_path="$output_path" \
    --bazel_startup_options="--output_user_root=$root/cache/bazel" \
    --bazel_options="--repository_cache=$root/cache/repository" \
    --bazel_options="--jobs=$jobs" \
    --bazel_options="--local_resources=cpu=$jobs" \
    --bazel_options="--local_resources=memory=16384"
