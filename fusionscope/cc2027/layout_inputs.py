"""Measure fixed classifier rewrites across paired inputs and lifetimes."""
import argparse
from functools import partial
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter_ns

from fusionscope.cc2027.classifier_layout import classifier_transposes
from fusionscope.cc2027.diagnostic_budget import save
from fusionscope.cc2027.partition_probe import ALIASES, compile_mode
from fusionscope.cc2027.vision_requests import program

CASES = ('shufflenetv2-x05', 'shufflenetv2-x05-logits', 'efficientnet-b0-logits')
LANES = ('native', 'native-repeat', 'packed')
PROCESSES, WARMUP, ROUNDS = 5, 5, 24
LIFETIMES = (1, 10, 100, 1000)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(assets, fixtures, out, case, process):
    import jax
    import jaxlib
    import numpy as np
    from fusionscope.cc2027.efficientnet_request import forward

    if jax.default_backend() != 'cpu' or len(os.sched_getaffinity(0)) != 4:
        raise ValueError('Use a CPU process pinned to four cores')
    jax.config.update('jax_enable_compilation_cache', False)
    manifest = json.loads((fixtures / 'manifest.json').read_text())
    model = case.removesuffix('-logits') if case.startswith('shufflenet') else case
    params_path = assets / 'vision-extension' / (model + '.npz')
    reference_path = fixtures / (model + '.npz')
    if digest(params_path) != manifest['models'][model]['parameter_fixture_sha256']:
        raise ValueError('Parameter fixture differs')
    if digest(reference_path) != manifest['models'][model]['reference_sha256']:
        raise ValueError('Reference fixture differs')
    if digest(fixtures / 'inputs.npz') != manifest['inputs_sha256']:
        raise ValueError('Input fixture differs')
    with np.load(params_path, allow_pickle=False) as data:
        params = {k: data[k] for k in data.files if k not in
                  {'image', 'logits', 'count0', 'count1', 'count2', 'count3'}}
    with np.load(reference_path, allow_pickle=False) as data:
        references = {key: data[key] for key in data.files}
    with np.load(fixtures / 'inputs.npz', allow_pickle=False) as data:
        images = data['images']
    if len(images) != 20 or [hashlib.sha256(x.tobytes()).hexdigest() for x in images] != manifest['input_sha256']:
        raise ValueError('Fixed 20-input sequence differs')
    params = jax.device_put(params)
    inputs = [(jax.device_put(image[None]), params) for image in images]
    if model.startswith('shufflenet'):
        original, packed = program(model), program(model, packed_classifier=True)
        weight_key = 'fc.weight'
        if case.endswith('-logits'):
            original_full, packed_full = original, packed
            original = lambda *args: original_full(*args)[:1]
            packed = lambda *args: packed_full(*args)[:1]
    else:
        original, packed = forward, partial(forward, packed_classifier=True)
        weight_key = 'classifier.1.weight'
    start = perf_counter_ns()
    weight = jax.device_put(np.ascontiguousarray(np.asarray(jax.device_get(params[weight_key])).T))
    weight.block_until_ready()
    pack_ns = perf_counter_ns() - start
    packed_params = {**params, weight_key: weight}
    packed_inputs = [(image, packed_params) for image, _ in inputs]
    jax.block_until_ready((inputs, packed_inputs))
    rng = random.Random(72198 + process)
    order = list(LANES)
    rng.shuffle(order)
    executables, builds, structures, validation = {}, {}, {}, {}
    out.mkdir(parents=True)
    for lane in order:
        args = packed_inputs[0] if lane == 'packed' else inputs[0]
        exe, builds[lane], _ = compile_mode(jax, packed if lane == 'packed' else original, args, 'native')
        executables[lane] = exe
        text = exe.as_text()
        (out / (lane + '.hlo')).write_text(text)
        structures[lane] = classifier_transposes(text)
    if structures['native'] != structures['native-repeat'] or not structures['native'] or structures['packed']:
        raise ValueError('Classifier transpose contract failed')
    for i in range(len(images)):
        baseline = None
        checks = {}
        for lane in LANES:
            output = jax.device_get(executables[lane](*(packed_inputs[i] if lane == 'packed' else inputs[i])))
            np.testing.assert_allclose(output[0][0], references['logits'][i], rtol=3e-4, atol=3e-4)
            if baseline is None:
                baseline = output
            for actual, expected in zip(output[1:], baseline[1:], strict=True):
                np.testing.assert_array_equal(actual, expected)
            checks[lane] = {'logit_max_abs_error': float(np.max(np.abs(output[0][0] - references['logits'][i]))),
                'source_count_mismatches': [int(np.count_nonzero(value.reshape(-1) != references[f'count{k}'][i]))
                                            for k, value in enumerate(output[1:])]}
        validation[str(i)] = checks
    executables.update({alias: executables['native'] for alias in ALIASES})
    samples = [{lane: [] for lane in executables} for _ in images]
    for repeat in range(-WARMUP, ROUNDS):
        schedule = [(i, lane) for i in range(len(images)) for lane in executables]
        rng.shuffle(schedule)
        for i, lane in schedule:
            args = packed_inputs[i] if lane == 'packed' else inputs[i]
            start = perf_counter_ns()
            jax.block_until_ready(executables[lane](*args))
            if repeat >= 0:
                samples[i][lane].append(perf_counter_ns() - start)
    save(out / 'run.json', {'experiment': 'CC-PART-20', 'case': case, 'process': process,
         'jax': jax.__version__, 'jaxlib': jaxlib.__version__, 'affinity': sorted(os.sched_getaffinity(0)),
         'manifest_sha256': digest(fixtures / 'manifest.json'), 'input_sha256': manifest['input_sha256'],
         'parameter_fixture_sha256': digest(params_path), 'warmup': WARMUP, 'rounds': ROUNDS,
         'build_ns': builds, 'pack_ns': pack_ns, 'classifier_transposes': structures,
         'validation': validation, 'samples_ns': samples})


def report(root):
    result = {}
    for case in CASES:
        records = [json.loads((root / case / f'p{i}/run.json').read_text()) for i in range(PROCESSES)]
        for i, r in enumerate(records):
            if r['case'] != case or r['process'] != i or len(r['samples_ns']) != 20:
                raise ValueError('Incomplete multi-input cohort')
            if any(r[key] != records[0][key] for key in ('manifest_sha256', 'input_sha256',
                    'parameter_fixture_sha256', 'affinity', 'rounds', 'warmup', 'classifier_transposes')):
                raise ValueError('Multi-input provenance changed between processes')
            for lane in LANES:
                observed = classifier_transposes((root / case / f'p{i}/{lane}.hlo').read_text())
                if observed != r['classifier_transposes'][lane]:
                    raise ValueError('Recorded classifier structure differs')
            if r['rounds'] != ROUNDS or r['warmup'] != WARMUP:
                raise ValueError('Multi-input timing protocol changed')
            if set(r['validation']) != {str(index) for index in range(20)}:
                raise ValueError('Missing per-input output validation')
            if any(set(check) != set(LANES) for check in r['validation'].values()):
                raise ValueError('Missing per-lane output validation')
            for samples in r['samples_ns']:
                if set(samples) != set((*LANES, *ALIASES)) or any(len(x) != ROUNDS for x in samples.values()):
                    raise ValueError('Missing input/lane timings')
        rows = []
        for index in range(20):
            times = [{lane: median(values) for lane, values in r['samples_ns'][index].items()} for r in records]
            savings = [r['native'] - r['packed'] for r in times]
            floor = max(abs(median(r[a] - r[b] for r in times))
                        for a, b in combinations(('native', *ALIASES), 2))
            value = median(savings)
            signs = sum(x > 0 for x in savings)
            rows.append({'index': index, 'identity': index % 10, 'stratum': 'natural' if index < 10 else 'dim',
                         'input_sha256': records[0]['input_sha256'][index],
                         'native_ns': median(r['native'] for r in times), 'savings_ns': value,
                         'floor_ns': floor, 'positive_processes': signs, 'paired_savings_ns': savings,
                         'native_rebuild_ns': median(r['native-repeat'] - r['native'] for r in times),
                         'resolved_positive': value > floor and signs >= 4,
                         'resolved_negative': -value > floor and sum(x < 0 for x in savings) >= 4})
        lifetime = {}
        for calls in LIFETIMES:
            savings, rebuild = [], []
            for r in records:
                per_input = [{lane: median(vals) for lane, vals in samples.items()} for samples in r['samples_ns']]
                native = r['build_ns']['native'] + calls * mean(t['native'] for t in per_input)
                packed = r['build_ns']['packed'] + r['pack_ns'] + calls * mean(t['packed'] for t in per_input)
                savings.append(native - packed)
                rebuild.append(native - r['build_ns']['native-repeat']
                               - calls * mean(t['native-repeat'] for t in per_input))
            lifetime[str(calls)] = {'median_saving_ns': median(savings), 'process_savings_ns': savings,
                                   'native_rebuild_saving_ns': median(rebuild),
                                   'process_native_rebuild_savings_ns': rebuild}
        result[case] = {'inputs': rows, 'lifetime_accounting': lifetime,
                        'median_pack_ns': median(r['pack_ns'] for r in records),
                        'median_build_ns': {k: median(r['build_ns'][k] for r in records) for k in LANES},
                        'fixture_sha256': records[0]['manifest_sha256'],
                        'source_count_mismatches': sum(sum(check['native']['source_count_mismatches'])
                                                      for r in records for check in r['validation'].values())}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--assets', type=Path)
    p.add_argument('--fixtures', type=Path)
    p.add_argument('--case', choices=CASES)
    p.add_argument('--process', type=int, choices=range(PROCESSES))
    a = p.parse_args()
    if a.process is None:
        print(json.dumps(report(a.root), indent=2, allow_nan=False))
    else:
        run(a.assets, a.fixtures, a.root / a.case / f'p{a.process}', a.case, a.process)
