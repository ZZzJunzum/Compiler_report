"""Enumerate every remaining upstream S-preset JAX workload without timing selection."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from fusionscope.cc2027.npbench_adapter import CASES, EXTENDED_CASES, REVISION


def run(assets, out):
    upstream = assets / 'npbench'
    assert (upstream / 'REVISION').read_text().strip() == REVISION
    available = set()
    for path in (upstream / 'bench_info').glob('*.json'):
        config = json.loads(path.read_text())['benchmark']
        kernel = upstream / 'npbench/benchmarks' / config['relative_path'] / (config['module_name'] + '_jax.py')
        if kernel.is_file():
            available.add(f'npbench-{path.stem}-S')
    if available != set((*CASES, *EXTENDED_CASES)):
        raise ValueError('Upstream native-JAX inventory differs from the frozen 53-workload set')
    out.mkdir(parents=True, exist_ok=True)
    for case in EXTENDED_CASES:
        folder = out / case
        if (folder / 'record.json').exists():
            continue
        folder.mkdir(exist_ok=True)
        print(case, flush=True)
        with (folder / 'preflight.log').open('w') as log:
            try:
                result = subprocess.run([sys.executable, '-B', '-m', 'fusionscope.cc2027.npbench_inventory',
                    '--assets', str(assets), '--out', str(out), '--case', case],
                    stdout=log, stderr=subprocess.STDOUT, timeout=180)
                if result.returncode == 0 and (folder / 'record.json').exists():
                    continue
                reason = f'Preflight process exited {result.returncode}; see preflight.log'
            except subprocess.TimeoutExpired:
                reason = 'Reference plus native compilation exceeded the prespecified 180-second preflight limit'
        (folder / 'record.json').write_text(json.dumps({'case': case, 'status': 'incomplete',
                                                      'reason': reason}, indent=2) + '\n')
    summary = {case: json.loads((out / case / 'record.json').read_text()) for case in EXTENDED_CASES}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    run(args.assets, args.out)
