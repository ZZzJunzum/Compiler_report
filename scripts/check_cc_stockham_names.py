"""Explain remaining Stockham differences without relaxing the exact audit."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from fusionscope.ispass2027.compiler_audit import FUNCTION, artifact_sets


def report(root):
    rows = []
    for process, build in ((1, 2), (1, 3), (2, 2)):
        definitions = []
        for index in (0, build):
            files = artifact_sets(root / f'p{process}/build{index}/compiler')
            source = files['multiply_bitcast_fusion_kernel_module.ir-with-opt.ll'].read_text()
            definitions.append(next(m[0] for m in FUNCTION.finditer(source)
                                    if m['name'] == 'multiply_bitcast_fusion'))

        def canonical(source):
            identifiers = {}
            # Only rename LLVM local identifiers; retain instruction order,
            # globals, literal values, types and metadata references.
            return re.sub(r'%(?:"[^"\n]+"|[-a-zA-Z$._0-9]+)',
                          lambda m: identifiers.setdefault(m[0], f'%local{len(identifiers)}'), source)

        rows.append({'process': process, 'build': build,
                     'local_identifier_renaming_equal': canonical(definitions[0]) == canonical(definitions[1]),
                     'original_function_sha256': [hashlib.sha256(s.encode()).hexdigest() for s in definitions]})
    return {'scope': 'explanatory comparison only; exact audit still rejects these changes',
            'comparisons': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.root), indent=2))
