"""Inventory and verify the fixed cross-version scoped-reduction panel."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles

from fusionscope.cc2027.partition_probe import (ALIASES, CALIBRATION_PAIRS, CASES, MODES,
    compile_mode, partition_count, program, reduction_candidates, structure, test_inputs)
from fusionscope.ispass2027.compiler_audit import artifact_sets, changes, functions, signatures


def checked_structure(folder, record):
    """Reconstruct the intervention contract from saved HLO, not status flags."""
    kernels = {lane: structure((folder / f'{lane}.hlo').read_text()) for lane in MODES}
    if kernels != record['kernels']:
        raise ValueError('Recorded version graph differs from archived HLO')
    native, scoped, disabled = (kernels[lane] for lane in MODES)
    target = record['target']
    if reduction_candidates((folder / 'native.hlo').read_text()) != [target]:
        raise ValueError('Archived target selection differs')
    if set(native) != set(scoped) or any(native[name] != scoped[name] for name in native if name != target):
        raise ValueError('A non-target graph changed in the scoped version lane')
    if partition_count(scoped[target]) != 1 or any(partition_count(row) != 1 for row in disabled.values()):
        raise ValueError('Version lane retains unexpected task assignments')
    if (record['stablehlo_sha256'] != hashlib.sha256((folder / 'input.mlir').read_bytes()).hexdigest()
            or set(record['validation_max_abs_error']) != set(MODES)
            or any(not errors for errors in record['validation_max_abs_error'].values())):
        raise ValueError('Missing version input or output validation evidence')
    return kernels


def inventory(out):
    import jax
    import jaxlib

    out.mkdir(parents=True)
    records = {}
    for case in CASES:
        _, values, _ = test_inputs(case, 0)
        executable, _, stable = compile_mode(jax, program(case.split('-')[0]), jax.device_put(values), 'native')
        hlo = executable.as_text()
        (out / (case + '.hlo')).write_text(hlo)
        candidates = reduction_candidates(hlo)
        kernels = structure(hlo)
        records[case] = {'candidates': candidates,
                         'tasks': {name: partition_count(kernels[name]) for name in candidates},
                         'stablehlo_sha256': hashlib.sha256(stable.encode()).hexdigest()}
    data = {'jax': jax.__version__, 'jaxlib': jaxlib.__version__, 'cases': records}
    (out / 'inventory.json').write_text(json.dumps(data, indent=2) + '\n')


def report(root):
    inv = json.loads((root / 'inventory/inventory.json').read_text())
    if set(inv['cases']) != set(CASES):
        raise ValueError('Incomplete version inventory')
    output = {'jax': inv['jax'], 'jaxlib': inv['jaxlib'], 'cases': {}}
    for case, entry in inv['cases'].items():
        candidates = reduction_candidates((root / 'inventory' / (case + '.hlo')).read_text())
        if candidates != entry['candidates']:
            raise ValueError('Candidate inventory differs')
        if len(candidates) != 1:
            output['cases'][case] = {**entry, 'status': 'selector_abstention'}
            continue
        target, = candidates
        audit_root = root / 'audit' / case
        audit = json.loads((audit_root / 'run.json').read_text())
        checked_structure(audit_root, audit)
        if (audit['case'] != case or audit['target'] != target or audit['jax'] != inv['jax']
                or audit['jaxlib'] != inv['jaxlib']):
            raise ValueError('Version audit provenance differs')
        native_files = artifact_sets(audit_root / 'compiler/native')
        for lane in MODES[1:]:
            files = artifact_sets(audit_root / 'compiler' / lane)
            actual = {'objects_and_reports': changes(signatures(native_files), signatures(files)),
                      'functions': changes(functions(native_files), functions(files))}
            if audit['audit'][lane] != actual:
                raise ValueError('Version code audit differs')
        scoped = audit['audit']['target-off']
        expected = {target.replace('-', '_')} if entry['tasks'][target] > 1 else set()
        if {name.replace('-', '_') for name in scoped['functions']} != expected:
            raise ValueError('Version scoped function changes outside target')
        if len([name for name in scoped['objects_and_reports'] if name.endswith('.o')]) != len(expected):
            raise ValueError('Version scoped object count differs')
        rows = []
        for process in range(5):
            folder = root / 'timing' / case / f'p{process}'
            record = json.loads((folder / 'run.json').read_text())
            checked_structure(folder, record)
            if (record['process'] != process or record['case'] != case or record['target'] != target
                    or record['jax'] != inv['jax'] or record['kernels'] != audit['kernels']
                    or record['jaxlib'] != inv['jaxlib'] or record['seed'] != 71103 + process
                    or record['affinity'] != audit['affinity'] or record['rounds'] != 32
                    or record['warmup'] != 8
                    or record['stablehlo_sha256'] != hashlib.sha256((folder / 'input.mlir').read_bytes()).hexdigest()):
                raise ValueError('Version timing cohort differs')
            samples = record['timings_ns']
            if set(samples) != set((*MODES, *ALIASES)) or any(len(x) != 32 for x in samples.values()):
                raise ValueError('Missing version timing cells')
            rows.append({name: median(values) for name, values in samples.items()})
        floor = quantiles([abs(median(row[a] - row[b] for row in rows))
                           for a, b in CALIBRATION_PAIRS], n=20, method='inclusive')[-1]
        contrasts = {a + '_minus_' + b: [row[a] - row[b] for row in rows]
                     for a, b in (('target-off', 'native'), ('pass-off', 'native'), ('pass-off', 'target-off'))}
        output['cases'][case] = {**entry, 'status': 'measured', 'floor_ns': floor,
             'contrasts_ns': {name: median(values) for name, values in contrasts.items()},
             'process_contrasts_ns': contrasts,
             'changed_functions': {lane: sorted(audit['audit'][lane]['functions']) for lane in MODES[1:]}}
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--inventory', action='store_true')
    a = p.parse_args()
    if a.inventory:
        inventory(a.root)
    else:
        print(json.dumps(report(a.root), indent=2, allow_nan=False))
