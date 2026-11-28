"""Archive public coverage before timing, including failed numerical validation."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_partition import write_evidence
from package_cc_public import public_evidence
from fusionscope.cc2027.npbench_adapter import EXTENDED_CASES, REVISION


def report(root):
    inventory = json.loads((root / 'inventory/summary.json').read_text())
    if set(inventory) != set(EXTENDED_CASES):
        raise ValueError('Incomplete extended inventory')
    for case, record in inventory.items():
        actual = json.loads((root / 'inventory' / case / 'record.json').read_text())
        if record != actual:
            raise ValueError('Summary differs from per-case provenance')
        if record.get('upstream_revision') != REVISION:
            raise ValueError('Missing source revision')
    return inventory


def package(root, upstream, output):
    repo = Path(__file__).resolve().parents[1]
    expected = report(root)
    with ZipFile(output, 'x', compression=ZIP_DEFLATED) as archive:
        for name in ('fusionscope/__init__.py', 'fusionscope/hlo.py',
                     'fusionscope/ispass2027/__init__.py', 'fusionscope/ispass2027/compiler_audit.py',
                     'fusionscope/cc2027/partition_probe.py', 'fusionscope/cc2027/diagnostic_budget.py',
                     'fusionscope/cc2027/efficientnet_request.py', 'fusionscope/cc2027/vision_requests.py',
                     'fusionscope/cc2027/npbench_adapter.py', 'fusionscope/cc2027/npbench_inventory.py',
                     'fusionscope/cc2027/public_census.py'):
            write_evidence(archive, repo / name, name)
        source_paths = {'LICENSE', 'REVISION'}
        for case, record in expected.items():
            source_paths.update(record['source_hashes'])
            for path in sorted((root / 'inventory' / case).glob('*')):
                if path.is_file():
                    public_evidence(archive, path, str(path.relative_to(root)), root)
        public_evidence(archive, root / 'inventory/summary.json', 'inventory/summary.json', root)
        for name in sorted(source_paths):
            write_evidence(archive, upstream / name, 'upstream/' + name)
        archive.writestr('README.md', '''# NPBench extended coverage inventory
These are correctness and native-graph records, not completed diagnosis
timings. Source hashes and inputs specify all 37 additional S workloads.
The original 16-workload panel is a separate artifact. Numerical failures
remain recorded. Initial adapter attempts are preserved in the remote
experiment; the effective adapter is included here.
''')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('upstream', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    package(a.root, a.upstream, a.output)
