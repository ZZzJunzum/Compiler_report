#!/usr/bin/env bash
set -euo pipefail
project=$1 session=$2
cd "$session/experiment-source"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$session/tmp"
# A successful package installation is insufficient: reject a stock wheel
# before any timing if the scoped-cap compiler hook is absent.
nice -n 12 taskset -c 24-27 "$session/env/bin/python" -B - "$session/compiler-identity.json" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys
import jax
import jax.numpy as jnp
import jaxlib

if not jax.__version__.startswith('0.8.2') or not jaxlib.__version__.startswith('0.8.2'):
    raise ValueError('Cross-version run loaded an unexpected compiler release')
if jax.default_backend() != 'cpu':
    raise ValueError('The compiler preflight must use CPU')
os.environ['FUSIONSCOPE_CPU_PARTITION'] = 'fusionscope_deliberately_absent:1'
try:
    jax.jit(lambda x: jnp.sin(x) + 1).lower(jnp.ones((1024,))).compile()
except Exception as error:
    if 'FUSIONSCOPE_CPU_PARTITION did not match an entry fusion' not in str(error):
        raise
else:
    raise ValueError('Loaded compiler does not enforce the scoped-cap hook')
finally:
    os.environ.pop('FUSIONSCOPE_CPU_PARTITION')
root = Path(jaxlib.__file__).parent
binaries = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.glob('*.so'))}
Path(sys.argv[1]).write_text(json.dumps({'jax': jax.__version__, 'jaxlib': jaxlib.__version__,
    'scoped_hook_verified': True, 'binary_sha256': binaries}, indent=2) + '\n')
PY
for version in 082 0901; do
    python="$session/env/bin/python"
    [[ $version == 082 ]] || python="$project/policy/bin/python"
    result="$session/paired-$version"
    if [[ ! -s "$result/inventory/inventory.json" ]]; then
        nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.version_transfer "$result/inventory" --inventory
    fi
    mapfile -t cases < <("$python" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(*(c for c,r in d["cases"].items() if len(r["candidates"])==1),sep="\n")' "$result/inventory/inventory.json")
    for case in "${cases[@]}"; do
        if [[ ! -s "$result/audit/$case/run.json" ]]; then
            nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.partition_probe \
                --case "$case" --out "$result/audit/$case" --audit
        fi
        for process in 0 1 2 3 4; do
            if [[ ! -s "$result/timing/$case/p$process/run.json" ]]; then
                nice -n 12 taskset -c 24-27 "$python" -B -m fusionscope.cc2027.partition_probe \
                    --case "$case" --out "$result/timing/$case/p$process" --process "$process"
            fi
        done
    done
    "$python" -B -m fusionscope.cc2027.version_transfer "$result" > "$result/expected.json"
done
date -Iseconds > "$session/paired-finished.txt"
