"""Explore ADI elementwise sensitivity; preserve the original acceptance rule."""
import argparse
import json
from pathlib import Path


def metrics(actual, reference):
    import numpy as np

    delta = np.abs(actual.astype(np.longdouble) - reference.astype(np.longdouble))
    denominator = np.maximum(np.abs(reference), np.longdouble(1e-30))
    index = np.unravel_index(np.argmax(delta), delta.shape)
    return {'max_abs': float(delta.max()),
            'relative_l2': float(np.linalg.norm(delta) / np.linalg.norm(reference)),
            'max_rel': float((delta / denominator).max()),
            'worst_index': list(map(int, index)),
            'values': [float(actual[index]), float(reference[index])],
            'failed_cells': int(np.count_nonzero(delta > 3e-4 + 3e-4 * np.abs(reference)))}


def comparisons(values):
    return {label: metrics(values[a], values[b]) for label, a, b in (
        ('jax_vs_numpy64', 'jax', 'numpy64'),
        ('numpy64_repeat', 'numpy64_repeat', 'numpy64'),
        ('numpy64_vs_extended', 'numpy64', 'numpy_extended'),
        ('jax_vs_extended', 'jax', 'numpy_extended'))}


def run(assets, out):
    import jax
    import numpy as np
    from fusionscope.cc2027.npbench_adapter import request, module
    from fusionscope.cc2027.partition_probe import compile_mode

    if jax.default_backend() != 'cpu':
        raise ValueError('Use the CPU backend')
    out.mkdir(parents=True)
    provenance, inputs, function, reference = request('npbench-adi-S', assets)
    executable, _, stable = compile_mode(jax, function, inputs, 'native')
    directory = assets / 'npbench/npbench/benchmarks/polybench/adi'
    source = module(directory / 'adi.py').initialize(100)
    numpy_kernel = module(directory / 'adi_numpy.py').kernel
    values = {'jax': np.asarray(executable(*inputs)[0]), 'numpy64': reference[0],
              'numpy64_repeat': numpy_kernel(5, 100, source.copy()),
              'numpy_extended': numpy_kernel(5, 100, source.astype(np.longdouble))}
    np.savez(out / 'values.npz', **values)
    (out / 'input.mlir').write_text(stable)
    record = {'provenance': provenance, 'jax': jax.__version__, 'numpy': np.__version__,
              'longdouble_storage_bits': np.finfo(np.longdouble).bits,
              'longdouble_fraction_bits': np.finfo(np.longdouble).nmant,
              'comparisons': comparisons(values)}
    (out / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def replay(out):
    import numpy as np

    recorded = json.loads((out / 'result.json').read_text())['comparisons']
    with np.load(out / 'values.npz') as values:
        actual = comparisons(values)
    for label, row in actual.items():
        for key, value in row.items():
            if key in ('worst_index', 'failed_cells'):
                if value != recorded[label][key]:
                    raise ValueError(f'Numerical replay differs: {label}/{key}')
            else:
                np.testing.assert_allclose(value, recorded[label][key], rtol=1e-12, atol=1e-15)
    return actual


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--assets', type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.assets, a.out) if a.assets else replay(a.out), indent=2))
