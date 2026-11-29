"""Measure native compilation stability without interpreting timing effects."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from fusionscope.cc2027.npbench_adapter import request
from fusionscope.cc2027.partition_probe import compile_mode
from fusionscope.ispass2027.compiler_audit import artifact_sets, changes, functions, signatures

CASES = ('npbench-go_fast-S', 'npbench-jacobi_2d-S',
         'npbench-softmax-S', 'npbench-covariance-S')
EXTENDED_CASES = (*CASES, 'npbench-stockham_fft-S')
PROCESSES, BUILDS = 3, 4


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def run(assets, out, case, process):
    import jax
    import jaxlib
    import numpy as np

    if jax.default_backend() != 'cpu' or len(os.sched_getaffinity(0)) != 4:
        raise ValueError('Use CPU on four physical cores')
    if any(key.startswith('FUSIONSCOPE_CPU_PARTITION') for key in os.environ):
        raise ValueError('Native stability requires no partition overrides')
    jax.config.update('jax_enable_compilation_cache', False)
    provenance, inputs, function, reference = request(case, assets)
    out.mkdir(parents=True)
    stable, records = None, []
    for index in range(BUILDS):
        folder = out / f'build{index}'
        folder.mkdir()
        executable, elapsed, source = compile_mode(jax, function, inputs, 'native',
                                                   dump=folder / 'compiler')
        if stable is not None and stable != source:
            raise ValueError('StableHLO changed between native builds')
        stable = source
        (folder / 'input.mlir').write_text(source)
        (folder / 'native.hlo').write_text(executable.as_text())
        errors = []
        for actual, expected in zip(jax.device_get(executable(*inputs)), reference, strict=True):
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise ValueError('Reference output type changed')
            if np.issubdtype(expected.dtype, np.integer):
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-4)
            errors.append(float(np.max(np.abs(actual - expected))))
        records.append({'build': index, 'compile_ns': elapsed,
                        'max_abs_error': errors})
    save(out / 'run.json', {**provenance, 'case': case, 'process': process,
         'affinity': sorted(os.sched_getaffinity(0)), 'jax': jax.__version__,
         'jaxlib': jaxlib.__version__, 'builds': records,
         'stablehlo_sha256': hashlib.sha256(stable.encode()).hexdigest()})


def report(root, cases=CASES):
    result = {}
    for case in cases:
        processes = []
        for process in range(PROCESSES):
            folder = root / case / f'p{process}'
            record = json.loads((folder / 'run.json').read_text())
            if record['case'] != case or record['process'] != process:
                raise ValueError('Unexpected native stability cohort')
            if len(record['builds']) != BUILDS:
                raise ValueError('Incomplete native rebuilds')
            artifacts = [artifact_sets(folder / f'build{i}/compiler') for i in range(BUILDS)]
            hashes = [signatures(files) for files in artifacts]
            definitions = [functions(files, module_scoped=True) for files in artifacts]
            for i in range(BUILDS):
                source = (folder / f'build{i}/input.mlir').read_bytes()
                if hashlib.sha256(source).hexdigest() != record['stablehlo_sha256']:
                    raise ValueError('Archived input digest differs')
            contrasts = []
            for i in range(1, BUILDS):
                differences = changes(hashes[0], hashes[i])
                contrasts.append({'against_build0': i,
                    'functions': [f'{module}/{name}' for module, name in changes(definitions[0], definitions[i])],
                    'objects': [name for name in differences if name.endswith('.o')],
                    'other_artifacts': [name for name in differences if not name.endswith(('.o', '.ll'))]})
            processes.append({'process': process, 'comparisons': contrasts})
        result[case] = processes
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--case', choices=EXTENDED_CASES)
    parser.add_argument('--extended', action='store_true', help='Include the independently observed Stockham failure')
    parser.add_argument('--process', type=int, choices=range(PROCESSES))
    args = parser.parse_args()
    if args.case is None:
        print(json.dumps(report(args.out, EXTENDED_CASES if args.extended else CASES), indent=2))
    else:
        if args.assets is None or args.process is None:
            parser.error('A run needs --assets and --process')
        run(args.assets, args.out, args.case, args.process)
