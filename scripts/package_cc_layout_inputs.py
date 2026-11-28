"""Package multi-input source-change evidence and replayable lifetime accounting."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_partition import CODE, write_evidence
from package_cc_public import public_evidence
from fusionscope.cc2027.layout_inputs import CASES, PROCESSES, report


def package(root, output):
    repo = Path(__file__).resolve().parents[1]
    expected = report(root)
    with ZipFile(output, 'x', compression=ZIP_DEFLATED) as archive:
        for name in dict.fromkeys((*CODE, 'fusionscope/cc2027/classifier_layout.py',
            'fusionscope/cc2027/layout_inputs.py', 'fusionscope/cc2027/npbench_adapter.py',
            'scripts/export_cc_layout_inputs.py', 'scripts/run_cc_layout_inputs.sh')):
            write_evidence(archive, repo / name, name)
        for path in sorted((root / 'fixtures').glob('*')):
            public_evidence(archive, path, str(path.relative_to(root)), root)
        for case in CASES:
            for process in range(PROCESSES):
                for path in sorted((root / case / f'p{process}').glob('*')):
                    if path.is_file() and path.suffix in ('.json', '.hlo'):
                        public_evidence(archive, path, str(path.relative_to(root)), root)
        archive.writestr('expected.json', json.dumps(expected, indent=2, allow_nan=False) + '\n')
        archive.writestr('README.md', '''# Classifier rewrite across paired inputs
Ten natural images and their ten dimmed partners; three fixed request
interfaces, five fresh processes each. Replays preserve input identities,
compiler structure, per-input output-validation records and timing rounds.
The original source parameter files are identified by SHA-256; raw weights
are not needed for this timing/accounting replay.

    python -m fusionscope.cc2027.layout_inputs . > actual.json
    cmp expected.json actual.json

Lifetime costs combine measured setup and execution components; they are
not independently timed cold-start services. Input variants are paired,
not twenty independently drawn natural scenes.
''')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    package(a.root, a.output)
