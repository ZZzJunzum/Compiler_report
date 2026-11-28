"""Verify the declared public panel, including inapplicable and failed audits."""
from collections import Counter
import argparse
import json
from pathlib import Path

from fusionscope.hlo import Module
from fusionscope.cc2027.diagnostic_budget import audit
from fusionscope.cc2027.differential_screen import evaluate
from fusionscope.cc2027.npbench_adapter import CASES, LARGE_CASES, EXTENDED_CASES, REVISION


def report(root):
    inventory = json.loads((root / 'inventory/summary.json').read_text())
    cases = next((cases for cases in (CASES, LARGE_CASES, EXTENDED_CASES)
                  if set(inventory) == set(cases)), None)
    if cases is None:
        raise ValueError('Public inventory is incomplete')
    output = {}
    for case in cases:
        entry = inventory[case]
        if entry['status'] != 'validated' and cases == EXTENDED_CASES:
            output[case] = {**entry, 'eligible': None,
                           'status': 'reference_validation_failed' if entry['status'] == 'failed'
                           else 'preflight_incomplete'}
            continue
        if entry['status'] != 'validated' or entry['upstream_revision'] != REVISION:
            raise ValueError(f'Unresolved correctness failure: {case}')
        provenance = {key: entry[key] for key in ('parameters', 'source_hashes', 'sha256', 'inputs', 'max_abs_error')}
        for key in ('reference_output_override', 'reference_output_indices'):
            if case in EXTENDED_CASES and entry.get(key) is not None:
                provenance[key] = entry[key]
        provenance['eligible'] = len(entry['eligible'])
        module = Module((root / 'inventory' / case / 'native.hlo').read_text())
        provenance['entry_operations'] = dict(Counter(op.kind for op in module.comps[module.entry]))
        if not entry['eligible']:
            output[case] = dict(provenance, status='no_partitioned_entry_fusion')
            continue
        failed = root / f'{case}-failure.json'
        if failed.is_file():
            # Reproduce the scope failure from preserved compiler artifacts.
            capture = root / 'audit' / case
            lanes = ['native', 'native-repeat', 'pass-off', *entry['eligible']]
            try:
                audit(capture, lanes)
            except ValueError as error:
                reason = str(error)
            else:
                raise ValueError(f'Archived audit no longer fails: {case}')
            output[case] = dict(provenance, status='scope_audit_failed', reason=reason)
        else:
            actual = evaluate(root, (case,))['requests'][case]
            stored = json.loads((root / f'{case}-report.json').read_text())['requests'][case]
            if actual != stored:
                raise ValueError(f'Public sweep replay differs: {case}')
            output[case] = dict(provenance, status='measured', diagnosis=actual)
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.root), indent=2, allow_nan=False))
