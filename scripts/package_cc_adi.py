"""Package the exploratory ADI check with raw output arrays and replay code."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_partition import write_evidence
from package_cc_public import public_evidence


def package(root, upstream, output):
    repo = Path(__file__).resolve().parents[1]
    record = json.loads((root / 'result.json').read_text())
    with ZipFile(output, 'x', compression=ZIP_DEFLATED) as archive:
        for name in ('fusionscope/__init__.py', 'fusionscope/hlo.py',
                     'fusionscope/ispass2027/__init__.py', 'fusionscope/ispass2027/compiler_audit.py',
                     'fusionscope/cc2027/adi_numerics.py', 'fusionscope/cc2027/npbench_adapter.py',
                     'fusionscope/cc2027/partition_probe.py'):
            write_evidence(archive, repo / name, name)
        for name in ('result.json', 'input.mlir', 'values.npz'):
            public_evidence(archive, root / name, name, root)
        for name in ('LICENSE', 'REVISION', *record['provenance']['source_hashes']):
            write_evidence(archive, upstream / name, 'upstream/' + name)
        archive.writestr('README.md', '''# Exploratory ADI numerical check
Replay recomputes metrics from saved outputs, including the NumPy repeat.
NumPy longdouble here has 63 fraction bits and 128 storage bits on x86 Linux;
the wider-arithmetic comparison is not an exact mathematical oracle.

    python -m fusionscope.cc2027.adi_numerics .

This follow-up does not relax the original elementwise acceptance rule.
No scoped timing is accepted for the ADI workload.
''')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('upstream', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    package(a.root, a.upstream, a.output)
