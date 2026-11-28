"""Test a source change suggested by the ShuffleNetV2 classifier diagnosis."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

from fusionscope.cc2027.diagnostic_budget import save
from fusionscope.cc2027.partition_probe import ALIASES, compile_mode, partition_count, structure
from fusionscope.hlo import Module
from fusionscope.cc2027.vision_requests import program, request

CASE = "shufflenetv2-x05"
LANES = ("native", "native-repeat", "packed")
PROCESSES = 5


def classifier_transposes(text):
    module = Module(text)
    entry = module.comps[module.entry]
    kernels = structure(text)
    return {op.name: partition_count(kernels[op.name]) for op in entry
            if op.kind == "fusion" and "transpose" in op.name and "fc_weight" in op.operands}


def run(assets, folder, process):
    import jax
    import numpy as np

    jax.config.update("jax_enable_compilation_cache", False)
    provenance, inputs, default, expected = request(CASE, assets)
    image, params = inputs
    rng = random.Random(72198 + process)
    ordered = list(LANES)
    rng.shuffle(ordered)
    pack_start = perf_counter_ns()
    weight = jax.device_put(np.ascontiguousarray(np.asarray(jax.device_get(params["fc.weight"])).T))
    weight.block_until_ready()
    pack_ns = perf_counter_ns() - pack_start
    packed_inputs = (image, {**params, "fc.weight": weight})
    packed = program(CASE, packed_classifier=True)
    executables, builds, errors = {}, {}, {}
    folder.mkdir(parents=True)
    for lane in ordered:
        arguments = packed_inputs if lane == "packed" else inputs
        function = packed if lane == "packed" else default
        executable, build, _ = compile_mode(jax, function, arguments, "native")
        executables[lane] = (executable, arguments)
        builds[lane] = build
        (folder / f"{lane}.hlo").write_text(executable.as_text())
        logits, *counts = jax.device_get(executable(*arguments))
        np.testing.assert_allclose(logits, expected[0], rtol=3e-4, atol=3e-4)
        for actual, reference in zip(counts, expected[1:], strict=True):
            np.testing.assert_array_equal(actual, reference)
        errors[lane] = float(np.max(np.abs(logits - expected[0])))
    executables.update({alias: executables["native"] for alias in ALIASES})
    samples = {lane: [] for lane in executables}
    for repetition in range(-10, 36):
        order = list(executables)
        rng.shuffle(order)
        for lane in order:
            executable, arguments = executables[lane]
            start = perf_counter_ns()
            jax.block_until_ready(executable(*arguments))
            if repetition >= 0:
                samples[lane].append(perf_counter_ns() - start)
    save(folder / "run.json", {"fixture": provenance["sha256"], "pack_ns": pack_ns,
         "build_ns": builds, "max_abs_error": errors, "samples_ns": samples})


def report(root):
    records, hlos = [], []
    for index in range(PROCESSES):
        folder = root / f"p{index}"
        record = json.loads((folder / "run.json").read_text())
        if set(record["samples_ns"]) != set((*LANES, *ALIASES)) or any(
                len(samples) != 36 for samples in record["samples_ns"].values()):
            raise ValueError("Incomplete shuffled timing panel")
        records.append(record)
        hlos.append({lane: classifier_transposes((folder / f"{lane}.hlo").read_text()) for lane in LANES})
    if len({record["fixture"] for record in records}) != 1 or any(row != hlos[0] for row in hlos):
        raise ValueError("Fixture or classifier HLO changed between processes")
    rows = [{lane: median(samples) for lane, samples in record["samples_ns"].items()} for record in records]
    floor = max(abs(median(row[a] - row[b] for row in rows)) for a, b in combinations(("native", *ALIASES), 2))
    result = {
        "native_ns": median(row["native"] for row in rows),
        "paired_savings_ns": [row["native"] - row["packed"] for row in rows],
        "alias_floor_ns": floor,
        "native_rebuild_ns": median(row["native-repeat"] - row["native"] for row in rows),
        "pack_ns": median(row["pack_ns"] for row in records),
        "build_delta_ns": median(row["build_ns"]["packed"] - row["build_ns"]["native"] for row in records),
        "classifier_transposes": hlos[0],
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--process", type=int, choices=range(PROCESSES))
    args = parser.parse_args()
    if args.process is None:
        print(json.dumps(report(args.root), indent=2, allow_nan=False))
    else:
        run(args.assets, args.root / f"p{args.process}", args.process)
