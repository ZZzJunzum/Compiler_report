"""Archive the paired compiler-version panel after both runs verify."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_partition import CODE, write_evidence
from package_cc_public import public_evidence
from fusionscope.cc2027.version_transfer import report


def package(root, output):
    repo = Path(__file__).resolve().parents[1]
    expected = {version: report(root / f'paired-{version}') for version in ('082', '0901')}
    identity = json.loads((root / 'compiler-identity.json').read_text())
    if (not identity['scoped_hook_verified'] or not identity['binary_sha256']
            or identity['jax'] != expected['082']['jax']
            or identity['jaxlib'] != expected['082']['jaxlib']):
        raise ValueError('Compiler identity does not match the paired run')
    with ZipFile(output, 'x', compression=ZIP_DEFLATED) as archive:
        for name in dict.fromkeys((*CODE, 'fusionscope/cc2027/npbench_adapter.py',
                                   'fusionscope/cc2027/version_transfer.py',
                                   'scripts/run_cc_version_transfer.sh',
                                   'scripts/build_cc_xla_082.sh',
                                   'scripts/install_cc_xla_082.sh',
                                   'docs/experiments/cc2027-second-xla.md')):
            write_evidence(archive, repo / name, name)
        for version in expected:
            folder = root / f'paired-{version}'
            for path in sorted(folder.rglob('*')):
                if path.is_file() and (path.suffix in ('.hlo', '.mlir', '.json', '.o')
                                      or path.name.endswith(('ir-with-opt.ll', 'buffer-assignment.txt', 'memory-usage-report.txt'))):
                    public_evidence(archive, path, str(path.relative_to(root)), root)
        for name in ('compiler-identity.json', 'patch-applied.sha256', 'wheel.sha256', 'environment.txt'):
            path = root / name
            if path.exists():
                # Checksums list paths only within this build directory.
                data = path.read_text().replace(str(root), 'workspace')
                from package_cc_partition import IDENTIFIERS
                if IDENTIFIERS.search(data.encode()):
                    raise ValueError(f'Host identifier remains in {name}')
                archive.writestr(name, data)
        archive.writestr('expected.json', json.dumps(expected, indent=2, allow_nan=False) + '\n')
        archive.writestr('README.md', '''# Paired compiler-version intervention panel
The two versions run the same 12 controlled workloads on the same Intel
core mask. A selector abstention is not an unrun timing case. Replays
check archived HLO, generated code, input identity and all five processes.
The compiler-identity record checks that the 0.8.2 binary exposes the
scoped intervention hook before any timing is accepted.

    python -m fusionscope.cc2027.version_transfer paired-082 > actual-082.json
    python -m fusionscope.cc2027.version_transfer paired-0901 > actual-0901.json

Compare each result with its version entry in expected.json. Version-to-
version absolute latency is not a one-variable scheduling intervention.
''')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    package(a.root, a.output)
