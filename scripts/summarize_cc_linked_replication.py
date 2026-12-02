"""Replay the new cohort's raw records and report every planned contrast.

No values are imputed for rejected or missing runs. Medians are paired within
each fresh process. This report keeps serial/native identity-control timings
visible without attributing their fluctuations to a code change.
"""
import argparse
import json
from pathlib import Path
from statistics import median

from fusionscope.cc2027 import linked_timing as linked
from scripts.run_cc_linked_replication import read, verify


def summarize(root):
    result = verify(root)
    plan = read(root / 'plan.json')
    result['case_results'] = {}
    for case in plan['cases']:
        name = case['case']
        rows = [read(root / 'main' / name / f'p{i}' / 'run.json')
                for i in range(plan['processes_per_case'])]
        summary = result['panels']['main'][name]
        if summary['status'] != 'complete':
            result['case_results'][name] = {'status': summary['status'], 'effects': None,
                                           'process_reasons': summary['processes']}
            continue
        medians = [{lane: median(values) for lane, values in row['timings_ns'].items()} for row in rows]
        targets = {}
        for target in rows[0]['targets']:
            residual = [row['pass-off'] - row[target] for row in medians]
            value = median(residual)
            non_target_global_change = [
                any(item['symbol'].replace('-', '_') != target.replace('-', '_')
                    for item in row['audit']['pass-off']['changed_functions']) for row in rows]
            targets[target] = {
                **summary['effects'][target],
                'native_tasks': linked.partition_count(rows[0]['native_structure'][target]),
                'capped_tasks': 1,
                'changed_functions_per_process': [len(row['audit'][target]['changed_functions']) for row in rows],
                'changed_objects_per_process': [len(row['audit'][target]['changed_objects']) for row in rows],
                'residual_paired_ns': residual, 'residual_median_ns': value,
                'residual_above_floor_same_sign': abs(value) > summary['alias_floor_ns']
                    and sum(d * value > 0 for d in residual) >= 4,
                'global_changed_non_target_functions': non_target_global_change}
        build_totals = []
        object_counts, llvm_counts = [], []
        for i, row in enumerate(rows):
            manifests = [linked.read_binding(root / 'main' / name / f'p{i}', reference)[0]
                         for reference in row['bindings'].values()]
            build_totals.append(sum(m['build_ns'] for m in manifests))
            object_counts.append(sum(sum(n.endswith('.o') for n in m['files']) for m in manifests))
            llvm_counts.append(sum(sum(n.endswith('.ir-with-opt.ll') for n in m['files']) for m in manifests))
        result['case_results'][name] = {
            'status': 'complete', 'alias_floor_ns': summary['alias_floor_ns'],
            'native_median_ns': median(row['native'] for row in medians),
            'process_lane_medians_ns': medians,
            'global': summary['effects']['pass-off'],
            'native_repeat': summary['effects']['native-repeat'], 'targets': targets,
            'timed_executable_build_totals_ns': build_totals,
            'probe_build_ns': [row['probe_build_ns'] for row in rows],
            'object_files_per_process': object_counts, 'llvm_modules_per_process': llvm_counts,
            'source_preparation_cost_note': 'Model-reference preparation is outside these build totals; full worker elapsed time is retained in collection.jsonl.'}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    linked.save(args.out, report)
    print(json.dumps({'status': report['status'], 'counts': report['counts'], 'output': str(args.out)}, indent=2))
