"""Reproduce source evidence for the native parameter-order hypothesis.

This audits the two pinned source files; it does not prove a runtime cause
or validate the candidate ordering patch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

PINS = {
    '082': ('913ae2eaa3cb88971003592a90959685a78c9e30',
            'b0420fdca3789e659e314cae7ee38d1f13c613c458c00376a9d44dde51740d7f'),
    '0901': ('bb760b047bdbfeff962f0366ad5cc782c98657e0',
             '76a3e1d5118e7bd6e5f275818a0ef0440407d8e946068590ed03c84b93383f0b'),
}
FILE = 'xla/backends/cpu/codegen/computation_kernel_emitter.cc'


def audit(paths, out):
    out.mkdir(parents=True, exist_ok=True)
    records, sources = {}, {}
    for version, archive in paths.items():
        revision, expected = PINS[version]
        if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
            raise ValueError('Source archive does not match the pinned revision')
        with tarfile.open(archive) as stream:
            member, = [m for m in stream.getmembers() if m.name.endswith('/' + FILE)]
            source = stream.extractfile(member).read()
        text = source.decode()
        lines = text.splitlines()
        needles = [
            'absl::flat_hash_set<KernelApiIrBuilder::KernelParameter> arguments;',
            'absl::flat_hash_set<KernelApiIrBuilder::KernelParameter> results;',
            'arguments.begin(), arguments.end()),',
            'results.begin(), results.end()),',
        ]
        positions = {}
        for needle in needles:
            positions[needle] = [i + 1 for i, line in enumerate(lines) if needle in line]
            if len(positions[needle]) != 1:
                raise ValueError('The implicated source pattern changed')
        sources[version] = source
        (out / f'computation_kernel_emitter-{version}.cc').write_bytes(source)
        records[version] = {'revision': revision, 'archive_sha256': expected,
            'source_sha256': hashlib.sha256(source).hexdigest(), 'source_path': FILE,
            'pattern_lines': positions,
            'source_url': f'https://github.com/openxla/xla/blob/{revision}/{FILE}'}
    records['identical_source_files'] = sources['082'] == sources['0901']
    records['interpretation'] = ('Both pinned emitters pass unordered-set iteration order to kernel parameter vectors. '
                                  'This is a source-level hypothesis for slot permutations, not validated causality.')
    (out / 'source-order.json').write_text(json.dumps(records, indent=2) + '\n')
    return records


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('xla082', type=Path)
    p.add_argument('xla0901', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    print(json.dumps(audit({'082': a.xla082, '0901': a.xla0901}, a.out), indent=2))
