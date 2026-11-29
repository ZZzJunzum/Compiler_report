"""Archive native-rebuild controls with replayable, anonymized compiler output."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_partition import write_evidence
from package_cc_public import public_evidence
from fusionscope.cc2027.public_stability import CASES, EXTENDED_CASES, report


def package(root, upstream, output, extended=False):
    repo = Path(__file__).resolve().parents[1]
    cases = EXTENDED_CASES if extended else CASES
    expected = report(root, cases)
    with ZipFile(output, 'x', compression=ZIP_DEFLATED) as archive:
        for name in ('fusionscope/__init__.py', 'fusionscope/hlo.py',
                     'fusionscope/ispass2027/__init__.py',
                     'fusionscope/ispass2027/compiler_audit.py',
                     'fusionscope/cc2027/partition_probe.py',
                     'fusionscope/cc2027/npbench_adapter.py',
                     'fusionscope/cc2027/public_stability.py'):
            write_evidence(archive, repo / name, name)
        source_paths = {'LICENSE', 'REVISION'}
        for case in cases:
            for path in sorted((root / case).rglob('*')):
                if not path.is_file():
                    continue
                if path.name == 'run.json':
                    source_paths.update(json.loads(path.read_text())['source_hashes'])
                if path.suffix in ('.json', '.hlo', '.mlir', '.ll', '.o', '.txt'):
                    public_evidence(archive, path, str(path.relative_to(root)), root)
        for name in sorted(source_paths):
            write_evidence(archive, upstream / name, 'upstream/' + name)
        archive.writestr('expected.json', json.dumps(expected, indent=2) + '\n')
        command_flag = ' --extended' if extended else ''
        archive.writestr('README.md', f'''# Native compilation stability controls
{len(cases)} public S-preset workloads, three fresh processes, four native builds
per process. The three comparisons per process share their first build.
No latency or scheduling effect is inferred from native code differences.

    python -m fusionscope.cc2027.public_stability .{command_flag} > actual.json
    cmp expected.json actual.json
''')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('upstream', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--extended', action='store_true')
    a = p.parse_args()
    package(a.root, a.upstream, a.output, a.extended)
