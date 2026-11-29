"""Package the separately built parameter-order variant and GoFast diagnosis."""
import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_expansion import write_session
from package_cc_partition import CODE, IDENTIFIERS, HLO_PREFIX, write_evidence
from fusionscope.cc2027.differential_screen import evaluate


def package(root, upstream, output):
    repo = Path(__file__).resolve().parents[1]
    case = 'npbench-go_fast-S'
    expected = evaluate(root / 'diagnosis', (case,))
    if expected != json.loads((root / 'diagnosis/report.json').read_text()):
        raise ValueError('Variant diagnosis does not replay')
    with ZipFile(output, 'x', compression=ZIP_DEFLATED) as archive:
        for name in dict.fromkeys((*CODE, 'fusionscope/cc2027/npbench_adapter.py',
                                  'fusionscope/cc2027/differential_screen.py',
                                  'scripts/build_cc_stable_parameters.sh',
                                  'scripts/run_cc_stable_parameters.sh',
                                  'patches/xla/stable-computation-parameters.patch')):
            write_evidence(archive, repo / name, name)
        for name in ('compiler-identity.json', 'emitter.sha256', 'wheel.sha256',
                     'environment.txt', 'variant-jax-config.txt', 'baseline-jax-config.txt'):
            data = (root / name).read_bytes().replace(
                b'/mnt/data2/fangerqi/compiler_report', b'workspace')
            if IDENTIFIERS.search(data):
                raise ValueError(f'Identifier in {name}')
            archive.writestr('provenance/' + name, data)
        record = json.loads((root / 'diagnosis/audit' / case / 'run.json').read_text())
        for name in ('LICENSE', 'REVISION', *record['source_hashes']):
            write_evidence(archive, upstream / name, 'upstream/' + name)
        with tempfile.TemporaryDirectory() as directory:
            mirror = Path(directory)
            for source in (root / 'diagnosis').rglob('*'):
                if not source.is_file() or 'tmp' in source.relative_to(root / 'diagnosis').parts:
                    continue
                target = mirror / source.relative_to(root / 'diagnosis')
                target.parent.mkdir(parents=True, exist_ok=True)
                if source.suffix in ('.hlo', '.mlir', '.json', '.txt', '.ll'):
                    data = source.read_bytes().replace(b'/mnt/data2/fangerqi/compiler_report', b'workspace')
                    target.write_bytes(HLO_PREFIX.sub(b'"fusionscope/', data))
                else:
                    target.symlink_to(source.resolve())
            write_session(archive, mirror, 'diagnosis', (case,))
        archive.writestr('expected.json', json.dumps(expected, indent=2) + '\n')
        archive.writestr('README.md', '''# Parameter-order compiler variant
This separate JAX 0.8.2 build includes the cap hook and deterministic
computation-kernel parameter ordering. It does not replace the baseline.
Stability controls are in cc-stable-parameters-intel.zip. This archive adds
the five-process GoFast diagnosis, its exact code audit, profile and build
provenance. The binary identity was read from the unchanged environment
after the run; source, wheel and emitter hashes distinguish the variant.

    python -m fusionscope.cc2027.differential_screen diagnosis --case npbench-go_fast-S > actual.json
    cmp expected.json actual.json

The single candidate makes ranking trivial; no ranking advantage is claimed.
''')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    package(args.root, args.upstream, args.output)
