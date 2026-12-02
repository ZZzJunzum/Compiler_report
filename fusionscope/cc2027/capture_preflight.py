"""Measure dump-enabled versus dump-disabled native requests in a separate cohort.

The executable without dumps is serialized directly. Every captured object must
also occur in that executable's snapshot; the entire serialized protobuf need
not be byte-identical. This control does not measure a scoped intervention.
"""
import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns
from uuid import uuid4

from fusionscope.cc2027 import linked_timing as linked
from fusionscope.cc2027.partition_probe import (
    ALIASES, CALIBRATION_PAIRS, CASES, MODEL_CASES, OVERRIDE, compile_mode,
    program, structure, test_inputs,
)

SCHEMA = 'fusionscope-capture-preflight-v1'


def run(case, assets, out, process, warmup, rounds):
    import jax

    if jax.default_backend() != 'cpu' or any(name in os.environ for name in
            (OVERRIDE, 'FUSIONSCOPE_CPU_PARTITION_POLICY')):
        raise ValueError('Use CPU with no partition override')
    if process < 0 or warmup < 0 or rounds < 1:
        raise ValueError('Invalid process or timing configuration')
    if os.name == 'nt' and not str(out.resolve()).isascii():
        raise ValueError('Use an ASCII dump path on Windows')
    out.mkdir(parents=True, exist_ok=False)
    record = {'schema': SCHEMA, 'run_id': str(uuid4()), 'process': process, 'case': case,
              'driver_sha256': linked.file_digest(Path(__file__)),
              'process_instance_id': linked.PROCESS_INSTANCE_ID,
              'status': 'collecting', 'warmup': warmup, 'rounds': rounds}
    jax.config.update('jax_enable_compilation_cache', False)
    try:
        if case in CASES:
            seed, arrays, reference = test_inputs(case, process)
            provenance, inputs, function = {'seed': seed}, jax.device_put(arrays), program(case.split('-')[0])
        else:
            from fusionscope.cc2027.diagnostic_budget import request

            provenance, inputs, function, reference = request(case, assets)
        inputs = jax.block_until_ready(inputs)
        record.update(environment=linked.environment(jax), fixture=provenance,
                      inputs=linked.input_fingerprints(jax, inputs))
        rng = random.Random(913807 + process)
        order = ['native', 'captured']
        rng.shuffle(order)
        record['compile_order'] = order
        executables, sources, checks, builds = {}, {}, {}, {}
        snapshots = {}
        for lane in order:
            if lane == 'captured':
                bound = linked.compile_bound(jax, function, inputs, out, record['run_id'], lane, 'native', None)
                executable = bound.executable
                source = (out / bound.manifest['files']['input.mlir']['path']).read_text(encoding='utf8')
                record['captured_binding'] = bound.reference
                builds[lane] = bound.manifest['build_ns']
                snapshots[lane] = (out / bound.manifest['files']['executable.bin']['path']).read_bytes()
            else:
                executable, builds[lane], source = compile_mode(jax, function, inputs, 'native')
                runtime = executable.runtime_executable()
                snapshots[lane] = runtime.client.serialize_executable(runtime)
                record['native_executable_id'] = str(uuid4())
                record['native_runtime_fingerprint'] = linked.runtime_fingerprint(runtime)
                (out / 'native.bin').write_bytes(snapshots[lane])
            sources[lane] = source
            executables[lane] = executable
            (out / f'{lane}.hlo').write_text(executable.as_text(), encoding='utf8')
            checks[lane] = linked.validate_outputs(jax, executable, inputs, reference, case, provenance)
        if sources['native'] != sources['captured']:
            raise ValueError('Capture changed the input StableHLO')
        if (executables['native'] is executables['captured'] or
                executables['native'].runtime_executable() is bound.runtime):
            raise ValueError('The two independently compiled controls share an executable handle')
        if structure(executables['native'].as_text()) != structure(executables['captured'].as_text()):
            raise ValueError('Capture changed the compiled entry structure')
        files = linked.read_binding(out, record['captured_binding'])[1]
        linked.verify_object_payloads(files, snapshots['native'])
        (out / 'input.mlir').write_text(sources['native'], encoding='utf8')
        record.update(validation_max_abs_error=checks, build_ns=builds,
                      captured_objects_in_plain_executable=True,
                      stablehlo_sha256=linked.digest(sources['native'].encode()))
        raw_files = ['native.bin', 'native.hlo', 'captured.hlo', 'input.mlir']
        record['files_sha256'] = {name: linked.file_digest(out / name) for name in raw_files}
        references = {'native': record['native_executable_id'],
                      'captured': record['captured_binding']['executable_id']}
        record['timing_executable_ids'] = {**references, **{alias: references['native'] for alias in ALIASES}}
        lanes = {**executables, **{alias: executables['native'] for alias in ALIASES}}
        samples = {lane: [] for lane in lanes}
        record['round_order'] = []
        native_runtime = executables['native'].runtime_executable()
        if linked.affinity() != record['environment']['affinity']:
            raise ValueError('Affinity changed before timing')
        record['timing_started_ns'] = perf_counter_ns()
        for step in range(-warmup, rounds):
            order = list(lanes)
            rng.shuffle(order)
            record['round_order'].append(order)
            for lane in order:
                executable = lanes[lane]
                start = perf_counter_ns()
                jax.block_until_ready(executable(*inputs))
                duration = perf_counter_ns() - start
                if step >= 0:
                    samples[lane].append(duration)
        record.update(timing_finished_ns=perf_counter_ns(), timings_ns=samples)
        if (executables['native'].runtime_executable() is not native_runtime
                or executables['captured'].runtime_executable() is not bound.runtime
                or linked.affinity() != record['environment']['affinity']):
            raise ValueError('Executable identity or affinity changed during timing')
        linked.read_binding(out, record['captured_binding'])
        if any(linked.file_digest(out / name) != value for name, value in record['files_sha256'].items()):
            raise ValueError('A preflight artifact changed during timing')
        record['status'] = 'complete'
    except Exception as error:
        record.update(status='rejected', reason=f'{type(error).__name__}: {error}')
        linked.save(out / 'run.json', record)
        raise
    linked.save(out / 'run.json', record)
    verify(out)


def verify(root):
    row = json.loads((root / 'run.json').read_text(encoding='utf8'))
    if row['schema'] != SCHEMA:
        raise ValueError('Wrong capture-control protocol')
    if row['status'] == 'rejected':
        return {'status': 'rejected', 'reason': row['reason']}
    manifest, files = linked.read_binding(root, row['captured_binding'])
    if manifest['run_id'] != row['run_id'] or manifest['pid'] != row['environment']['pid']:
        raise ValueError('Capture binding belongs to another process')
    if set(row['files_sha256']) != {'native.bin', 'native.hlo', 'captured.hlo', 'input.mlir'}:
        raise ValueError('Missing capture-control artifact fingerprints')
    for name, value in row['files_sha256'].items():
        if linked.file_digest(linked.safe_path(root, name)) != value:
            raise ValueError('Capture-control raw file differs')
    linked.verify_object_payloads(files, (root / 'native.bin').read_bytes())
    if (not row['captured_objects_in_plain_executable']
            or structure((root / 'native.hlo').read_text(encoding='utf8')) != structure((root / 'captured.hlo').read_text(encoding='utf8'))
            or linked.digest((root / 'input.mlir').read_text(encoding='utf8').encode()) != row['stablehlo_sha256']
            or row['stablehlo_sha256'] != manifest['stablehlo_sha256']
            or linked.digest((root / 'captured.hlo').read_text(encoding='utf8').encode()) != manifest['hlo_sha256']
            or row['native_executable_id'] == manifest['executable_id']):
        raise ValueError('Capture-control code/source correspondence differs')
    expected = {'native': row['native_executable_id'], 'captured': manifest['executable_id'],
                **{alias: row['native_executable_id'] for alias in ALIASES}}
    if (row['status'] != 'complete' or row['timing_executable_ids'] != expected
            or set(row['timings_ns']) != set(expected) or set(row['validation_max_abs_error']) != {'native', 'captured'}
            or len(row['round_order']) != row['warmup'] + row['rounds']
            or any(set(order) != set(expected) or len(order) != len(expected) for order in row['round_order'])
            or any(len(values) != row['rounds'] or any(type(t) is not int or t <= 0 for t in values)
                   for values in row['timings_ns'].values())):
        raise ValueError('Missing capture-control timing cells or wrong executable')
    return {'status': 'complete', 'timing_samples': sum(map(len, row['timings_ns'].values()))}


def summarize(root, processes=5):
    expected = {f'p{i}' for i in range(processes)}
    if processes < 1 or {p.name for p in root.glob('p*') if p.is_dir()} != expected:
        raise ValueError('Process inventory differs from the capture-control plan')
    checked = [verify(root / f'p{i}') for i in range(processes)]
    rows = [json.loads((root / f'p{i}/run.json').read_text(encoding='utf8')) for i in range(processes)]
    if (any(row['process'] != i for i, row in enumerate(rows))
            or len({row['process_instance_id'] for row in rows}) != processes
            or len({row['run_id'] for row in rows}) != processes):
        raise ValueError('Expected distinct fresh processes')
    if any(row['status'] != 'complete' for row in checked):
        return {'status': 'rejected_cohort', 'processes': checked, 'effect_ns': None}
    for row in rows[1:]:
        for key in ('case', 'warmup', 'rounds', 'stablehlo_sha256', 'driver_sha256'):
            if row[key] != rows[0][key]: raise ValueError(f'Cohort mismatch: {key}')
        for key in ('affinity', 'jax', 'jaxlib', 'jaxlib_binary_sha256', 'source_sha256', 'flags'):
            if row['environment'][key] != rows[0]['environment'][key]: raise ValueError(f'Environment mismatch: {key}')
        if row['case'] not in CASES and (row['fixture'] != rows[0]['fixture'] or row['inputs'] != rows[0]['inputs']):
            raise ValueError('Model inputs differ across processes')
    medians = [{name: median(values) for name, values in row['timings_ns'].items()} for row in rows]
    paired = [row['captured'] - row['native'] for row in medians]
    floor = max(abs(median(row[a] - row[b] for row in medians)) for a, b in CALIBRATION_PAIRS)
    value = median(paired)
    above = processes >= 5 and abs(value) > floor and sum(v * value > 0 for v in paired) >= processes - 1
    return {'status': 'complete', 'case': rows[0]['case'], 'processes': checked,
            'paired_ns': paired, 'effect_ns': value, 'alias_floor_ns': floor,
            'timing_difference_above_floor': above, 'captured_objects_in_plain_executable': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--case', choices=(*CASES, *MODEL_CASES))
    action.add_argument('--summarize', type=int)
    action.add_argument('--verify', action='store_true')
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--process', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=8)
    parser.add_argument('--rounds', type=int, default=32)
    args = parser.parse_args()
    if args.case:
        run(args.case, args.assets, args.out, args.process, args.warmup, args.rounds)
        result = verify(args.out)
    else:
        result = verify(args.out) if args.verify else summarize(args.out, args.summarize)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
