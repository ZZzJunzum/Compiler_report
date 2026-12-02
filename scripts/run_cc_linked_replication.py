"""Collect a frozen linked-timing cohort; retain all rejected cells.

Run from the repository root under the plan's declared VM or host affinity. This runner
never changes the existing request implementations or historical result files.
The scope preflight is separate from both fifteen-process measured panels.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter_ns

from fusionscope.cc2027 import capture_preflight, linked_timing as linked
from fusionscope.cc2027 import replication_host


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'docs/plans/cc2027-linked-replication-20261130-v2.json'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def worker(args):
    plan = read(args.plan)
    case = next(row for row in plan['cases'] if row['case'] == args.case)
    if args.phase == 'capture':
        capture_preflight.run(args.case, args.assets, args.out, args.process,
                              case['warmup'], case['rounds'])
    else:
        targets = case['targets'] if isinstance(case['targets'], list) else None
        if args.phase == 'scope-preflight':
            if args.case != 'maxabs-large-heavy':
                raise ValueError('Environment preflight is the declared MaxAbs window cap')
            targets = [targets[0]]
        linked.run(args.case, args.assets, args.out, args.process, candidates=targets,
                   scoped_only=args.phase == 'scope-preflight',
                   warmup=0 if args.phase == 'scope-preflight' else case['warmup'],
                   rounds=1 if args.phase == 'scope-preflight' else case['rounds'])


def source_snapshot(out):
    # Include imported protocol files and model/reference preparation sources,
    # not just the new collector. No model data or personal SSH files are here.
    sources = sorted((ROOT / 'fusionscope').rglob('*.py'))
    sources += [Path(__file__), ROOT / 'protocol.json',
                ROOT / 'scripts/summarize_cc_linked_replication.py',
                ROOT / 'docs/plans/axis_probe_manifest.json',
                ROOT / 'docs/plans/partition_boundary.json',
                ROOT / 'docs/plans/cc2027-linked-replication-20261130.json',
                ROOT / 'docs/plans/cc2027-linked-replication-20261130-v2.json',
                ROOT / 'docs/experiments/bert_request_replication.txt',
                ROOT / 'patches/xla/fusion-partition-cap.patch',
                ROOT / 'scripts/build_partition_xla.sh',
                ROOT / 'scripts/export_partition_bert.py',
                ROOT / 'scripts/run_cc_linked_original_host.py',
                ROOT / 'scripts/check_cc_linked_host.py',
                ROOT / 'docs/plans/cc2027-linked-original-amd.json',
                ROOT / 'docs/plans/cc2027-linked-original-intel.json']
    manifest = {}
    for source in sources:
        name = source.relative_to(ROOT).as_posix()
        dest = out / 'source' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        manifest[name] = linked.file_digest(source)
    linked.save(out / 'source-manifest.json', manifest)
    return manifest


def verify_sources(out):
    for name, expected in read(out / 'source-manifest.json').items():
        if linked.file_digest(linked.safe_path(out / 'source', name)) != expected:
            raise ValueError(f'Frozen source differs: {name}')


def invoke(args, phase, case, process):
    out = args.out / phase / case / f'p{process}'
    log = args.out / 'logs' / f'{phase}-{case}-p{process}.txt'
    command = [sys.executable, '-B', '-m', 'scripts.run_cc_linked_replication',
               '--worker', '--phase', phase, '--case', case, '--process', str(process),
               '--out', str(out), '--assets', str(args.assets), '--plan', str(args.out / 'plan.json')]
    env = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    started = perf_counter_ns()
    with log.open('w', encoding='utf8') as stream:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    elapsed = perf_counter_ns() - started
    if (out / 'run.json').exists():
        checked = capture_preflight.verify(out) if phase == 'capture' else linked.verify_run(out)
    else:
        checked = {'status': 'external_block', 'reason': 'Process produced no run record; see retained log'}
    record = {'phase': phase, 'case': case, 'process': process, 'command': command,
              'returncode': completed.returncode, 'elapsed_ns': elapsed,
              'log': log.relative_to(args.out).as_posix(), **checked}
    with (args.out / 'collection.jsonl').open('a', encoding='utf8') as stream:
        stream.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)
    return record


def collect(args):
    plan = read(args.plan)
    if os.name != 'posix' or linked.affinity() != replication_host.planned_affinity(plan):
        raise ValueError('Use Linux with the exact affinity in the selected frozen plan')
    memory_kib = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                          if line.startswith('MemTotal:')))
    host = None
    if replication_host.is_physical(plan):
        host = replication_host.validate(plan, replication_host.snapshot())
    else:
        planned_kib = plan['hardware']['guest_memory_mib'] * 1024
        if os.cpu_count() != plan['hardware']['vcpus'] or not planned_kib - 512*1024 < memory_kib < planned_kib + 512*1024:
            raise ValueError('Restore the frozen measurement CPU/memory configuration before collecting')
    if any(os.environ.get(name) for name in ('XLA_FLAGS', 'FUSIONSCOPE_CPU_PARTITION',
                                             'FUSIONSCOPE_CPU_PARTITION_POLICY')):
        raise ValueError('Unexpected compiler environment override')
    args.out = args.out.resolve()
    args.assets = args.assets.resolve()
    for case in plan['cases']:
        if case['case'].startswith('bert'):
            fixture = args.assets / 'requests-replication' / 'bert-b4-s128.npz'
            if not fixture.is_file() or linked.file_digest(fixture) != case['fixture_sha256']:
                raise ValueError('BERT input fixture is absent or differs from the frozen plan')
            if read(fixture.with_suffix('.json'))['fixture_sha256'] != case['fixture_sha256']:
                raise ValueError('BERT fixture metadata differs from the frozen plan')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'logs').mkdir()
    shutil.copyfile(args.plan, args.out / 'plan.json')
    plan = read(args.out / 'plan.json')
    manifest = source_snapshot(args.out)
    environment = {
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'plan_sha256': linked.file_digest(args.out / 'plan.json'),
        'collector_sha256': linked.file_digest(Path(__file__)),
        'affinity': linked.affinity(), 'python': sys.executable}
    if host is not None:
        environment['host_hardware'] = host
    else:
        environment.update(guest_cpu_count=os.cpu_count(), guest_memtotal_kib=memory_kib)
    linked.save(args.out / 'collection-environment.json', environment)
    # An ineffective patch is an environment error, not a measured zero effect.
    preflight = invoke(args, 'scope-preflight', 'maxabs-large-heavy', 0)
    preflight_path = args.out / 'scope-preflight/maxabs-large-heavy/p0/run.json'
    preflight_record = read(preflight_path) if preflight_path.exists() else {}
    # A code-stability rejection is a research outcome. Keep it and collect all
    # planned processes; only earlier failures can make the cap environment
    # unusable. In particular, do not preselect a stable process before timing.
    scope_available = (preflight['status'] == 'complete' or
                       preflight_record.get('stage') == 'code_audit')
    window = preflight_record.get('native_structure', {}).get('wrapped_reduce-window')
    scope_available = scope_available and window is not None and linked.partition_count(window) > 1
    terminal = preflight_record.get('native_structure', {}).get('wrapped_reduce')
    scope_available = scope_available and terminal is not None and linked.partition_count(terminal) == 1
    if not scope_available:
        raise SystemExit('Environment preflight failed; fix its recorded cause before starting the main cohort')
    for phase in ('capture', 'main'):
        for process in range(plan['processes_per_case']):
            for case in plan['cases']:
                invoke(args, phase, case['case'], process)
    for name, expected in manifest.items():
        if linked.file_digest(ROOT / name) != expected:
            raise ValueError(f'Collector source changed during collection: {name}')
    if host is not None:
        after = replication_host.validate(plan, replication_host.snapshot())
        linked.save(args.out / 'host-hardware-after.json', after)
        if after != host:
            raise ValueError('Host hardware or package identity changed during collection')
    verify_sources(args.out)
    report = verify(args.out)
    linked.save(args.out / 'summary.json', report)
    print(json.dumps({'output': str(args.out), 'status': report['status'],
                      'counts': report['counts']}, indent=2), flush=True)


def verify(out):
    verify_sources(out)
    source_hashes = read(out / 'source-manifest.json')
    plan = read(out / 'plan.json')
    env = read(out / 'collection-environment.json')
    if linked.file_digest(out / 'plan.json') != env['plan_sha256']:
        raise ValueError('Frozen plan changed')
    if env['collector_sha256'] != source_hashes['scripts/run_cc_linked_replication.py']:
        raise ValueError('Collector identity differs from its frozen source')
    if env['affinity'] != replication_host.planned_affinity(plan):
        raise ValueError('Collector affinity differs from the frozen plan')
    if replication_host.is_physical(plan):
        replication_host.validate(plan, env['host_hardware'])
        after = read(out / 'host-hardware-after.json')
        replication_host.validate(plan, after)
        if after != env['host_hardware']:
            raise ValueError('Recorded host identity changed during collection')
    elif (env['guest_cpu_count'] != plan['hardware']['vcpus'] or
          abs(env['guest_memtotal_kib'] - plan['hardware']['guest_memory_mib'] * 1024) >= 512*1024):
        raise ValueError('Recorded guest resources differ from the frozen plan')
    collection = [json.loads(line) for line in (out / 'collection.jsonl').read_text(encoding='utf8').splitlines()]
    expected = [('scope-preflight', 'maxabs-large-heavy', 0)] + [
        (phase, case['case'], process) for phase in ('capture', 'main')
        for process in range(plan['processes_per_case']) for case in plan['cases']]
    if [(r['phase'], r['case'], r['process']) for r in collection] != expected:
        raise ValueError('Collection inventory/order differs; complete missing cells')
    panels, counts, compiler = {}, {}, None
    for phase in ('capture', 'main'):
        panels[phase] = {}
        processes = executables = samples = 0
        for case in plan['cases']:
            folder = out / phase / case['case']
            summary = (capture_preflight.summarize(folder, plan['processes_per_case']) if phase == 'capture'
                       else linked.summarize(folder, plan['processes_per_case']))
            panels[phase][case['case']] = summary
            for index in range(plan['processes_per_case']):
                row = read(folder / f'p{index}/run.json')
                current_compiler = {key: row['environment'][key] for key in
                    ('python', 'platform', 'jax', 'jaxlib', 'numpy', 'jaxlib_binary_sha256', 'flags', 'affinity')}
                if compiler is None:
                    compiler = current_compiler
                elif current_compiler != compiler:
                    raise ValueError('Compiler/environment identity changed across the formal panels')
                for module, value in row['environment']['source_sha256'].items():
                    stem = module.replace('.', '/')
                    if not any(source_hashes.get(path) == value for path in (stem + '.py', stem + '/__init__.py')):
                        raise ValueError(f'Runtime source differs from the frozen snapshot: {module}')
                if row['case'] != case['case'] or row['rounds'] != case['rounds'] or row['warmup'] != case['warmup']:
                    raise ValueError('Run configuration differs from plan')
                if row['environment']['affinity'] != replication_host.planned_affinity(plan):
                    raise ValueError('Run affinity differs from plan')
                if row['case'].startswith('bert') and row['fixture']['sha256'] != case['fixture_sha256']:
                    raise ValueError('BERT fixture differs from plan')
                if phase == 'main' and row.get('targets') is not None:
                    targets = case['targets'] if isinstance(case['targets'], list) else linked.reduction_candidates(
                        (folder / f'p{index}/probe.hlo').read_text(encoding='utf8'))
                    if row['targets'] != targets or (not isinstance(case['targets'], list) and len(targets) != 1):
                        raise ValueError('Run targets differ from the frozen target/selector plan')
                    if set(row['planned_lanes']) != {'native', 'native-repeat', 'pass-off', *targets}:
                        raise ValueError('Main run is missing a planned intervention/control lane')
                    if row['case'] == 'maxabs-large-heavy' and linked.partition_count(row['native_structure']['wrapped_reduce']) != 1:
                        raise ValueError('The planned MaxAbs terminal identity control is not already serial')
                if row['status'] == 'complete':
                    processes += 1
                    executables += 2 if phase == 'capture' else len(row['bindings'])
                    samples += sum(map(len, row['timings_ns'].values()))
        counts[phase] = {'complete_processes': processes, 'timed_executables': executables,
                         'timing_samples': samples}
        if processes == plan['main_expected_processes']:
            cfg = plan['capture_preflight'] if phase == 'capture' else plan
            wanted_executables = cfg['expected_timed_executables' if phase == 'capture' else 'main_expected_timed_executables']
            wanted_samples = cfg['expected_timing_samples' if phase == 'capture' else 'main_expected_timing_samples']
            if executables != wanted_executables or samples != wanted_samples:
                raise ValueError('Completed panel has missing/extra planned executable or timing cells')
    return {'status': 'complete' if all(s['status'] == 'complete' for p in panels.values() for s in p.values())
            else 'collected_with_rejections', 'plan_sha256': env['plan_sha256'],
            'panels': panels, 'counts': counts,
            'scope_preflight': linked.verify_run(out / 'scope-preflight/maxabs-large-heavy/p0')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--plan', type=Path, default=PLAN)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--collect', action='store_true')
    actions.add_argument('--verify', action='store_true')
    actions.add_argument('--worker', action='store_true')
    parser.add_argument('--phase', choices=('scope-preflight', 'capture', 'main'))
    parser.add_argument('--case')
    parser.add_argument('--process', type=int)
    args = parser.parse_args()
    if args.worker:
        worker(args)
    elif args.collect:
        if args.assets is None: parser.error('--collect requires --assets')
        collect(args)
    else:
        print(json.dumps(verify(args.out), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
