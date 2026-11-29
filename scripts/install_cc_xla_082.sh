#!/usr/bin/env bash
# Finalize an already-built, source-pinned wheel without substituting PyPI jaxlib.
set -euo pipefail
project=$1 session=$2
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_RELEASE=1
export PIP_CACHE_DIR="$session/cache/pip" TMPDIR="$session/tmp"
mapfile -t wheels < <(find "$session/wheels" -maxdepth 1 -name 'jaxlib-0.8.2*.whl' -type f)
[[ ${#wheels[@]} == 1 ]]
wheel=${wheels[0]}
"$project/policy/bin/python" - "$wheel" <<'PY'
from pathlib import Path
import sys
from zipfile import ZipFile
from email.parser import Parser
p = Path(sys.argv[1])
with ZipFile(p) as archive:
    name, = (x for x in archive.namelist() if x.endswith('.dist-info/METADATA'))
    record = Parser().parsestr(archive.read(name).decode())
    if record['Name'] != 'jaxlib' or not record['Version'].startswith('0.8.2'):
        raise ValueError('Unexpected local compiler wheel')
    print('Installing local compiler:', record['Name'], record['Version'])
PY
if [[ ! -x "$session/env/bin/python" ]]; then
    "$project/policy/bin/python" -m venv "$session/env"
fi
# Pin numerical dependencies to the existing timing environment; these do not
# install or resolve any alternate compiler wheel.
"$session/env/bin/python" -m pip install --cache-dir "$PIP_CACHE_DIR" \
    'numpy==2.3.5' 'scipy==1.18.1' 'ml_dtypes==0.7.0' 'opt_einsum==3.4.0'
"$session/env/bin/python" -m pip install --no-deps "$wheel"
"$session/env/bin/python" -m pip install --no-deps "$session/source/jax"
"$session/env/bin/python" -m pip freeze > "$session/environment.txt"
sha256sum "$wheel" > "$session/wheel.sha256"
# The queued experiment separately verifies the loaded versions and cap hook.
date -Iseconds > "$session/build-finished.txt"
