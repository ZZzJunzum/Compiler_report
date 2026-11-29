"""Package the declared public workload evidence with upstream provenance."""
import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_expansion import write_session
from package_cc_partition import CODE, IDENTIFIERS, HLO_PREFIX, write_evidence
from fusionscope.cc2027.npbench_adapter import CASES
from fusionscope.cc2027.public_report import report


def public_evidence(archive, path, name, root):
    data = path.read_bytes()
    if path.suffix in ('.hlo', '.mlir', '.json', '.txt', '.ll'):
        project = next((parent for parent in root.parents if parent.name == 'compiler_report'), root.parents[1])
        data = data.replace(str(project).encode(), b'workspace')
        data = HLO_PREFIX.sub(b'"fusionscope/', data)
    if IDENTIFIERS.search(data):
        raise ValueError(f"Host identifier remains in {name}")
    archive.writestr(name, data)


def package(root, upstream, output):
    repo = Path(__file__).resolve().parents[1]
    expected = report(root)
    with ZipFile(output, 'x', compression=ZIP_DEFLATED) as archive:
        for name in dict.fromkeys((*CODE, 'fusionscope/cc2027/npbench_adapter.py',
            'fusionscope/cc2027/npbench_inventory.py', 'fusionscope/cc2027/public_report.py',
            'fusionscope/cc2027/differential_screen.py')):
            write_evidence(archive, repo / name, name)
        write_evidence(archive, root / 'inventory/summary.json', 'inventory/summary.json')
        paths = {'LICENSE', 'REVISION'}
        for case, record in expected.items():
            paths.update(record['source_hashes'])
            source = root / 'inventory' / case
            for path in source.glob('*'):
                public_evidence(archive, path, str(Path('inventory') / case / path.name), root)
            if record['status'] == 'scope_audit_failed':
                archive.writestr(f'{case}-failure.json', json.dumps({'case':case,'status':record['status'],'reason':record['reason']},indent=2)+'\n')
            elif record['status'] == 'measured':
                write_evidence(archive, root / f'{case}-report.json', f'{case}-report.json')
        for name in sorted(paths):
            write_evidence(archive, upstream / name, 'upstream/' + name)
        eligible = [case for case, r in expected.items() if r['eligible']]
        # Reuse the exact raw evidence selection, sanitizing only textual source paths.
        # write_evidence checks before archive.writestr, so use a temporary text-only mirror.
        with tempfile.TemporaryDirectory(dir=root / 'tmp') as tmp:
            mirror = Path(tmp)
            for folder in ('audit', 'timing', 'profile'):
                for source in (root / folder).rglob('*'):
                    if not source.is_file():
                        continue
                    if source.suffix not in ('.hlo', '.mlir', '.json', '.gz', '.o', '.ll', '.txt'):
                        continue
                    target = mirror / source.relative_to(root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if source.suffix in ('.hlo', '.mlir', '.json'):
                        data = source.read_bytes().replace(str(root.parents[1]).encode(), b'workspace')
                        target.write_bytes(data)
                    else:
                        target.symlink_to(source.resolve())
            write_session(archive, mirror, '.', eligible)
        archive.writestr('expected.json', json.dumps(expected,indent=2,allow_nan=False)+'\n')
        presets = sorted({name.rsplit('-', 1)[1] for name in expected})
        archive.writestr('README.md', f'''# Public NPBench diagnosis panel
The upstream source revision and licenses are included. This is a declared
{len(expected)}-workload {','.join(presets)}-preset subset, not the full NPBench benchmark.

    python -m fusionscope.cc2027.public_report . > actual.json
    cmp expected.json actual.json

The replay verifies measured sweeps and reproduces archived scope failures.
Cases with no eligible entry fusion remain in the coverage denominator.
''')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path); p.add_argument('upstream',type=Path); p.add_argument('output',type=Path)
    a=p.parse_args(); package(a.root,a.upstream,a.output)
