"""Intervene on individual collateral fusions in the four-core attribution controls."""
import argparse
import json
from pathlib import Path
import random
from statistics import median, quantiles
from time import perf_counter_ns

from fusionscope.cc2027.partition_probe import (
    ALIASES, CALIBRATION_PAIRS, compile_mode, partition_count, program, structure, test_inputs,
)


CASES = ("maxabs-large-light", "maxabs-large-heavy", "moments-medium-heavy")


def run(case, process, output):
    import jax
    import numpy as np

    jax.config.update("jax_enable_compilation_cache", False)
    if jax.default_backend() != "cpu":
        raise ValueError("CPU is required")
    seed, arrays, reference = test_inputs(case, process)
    inputs = jax.block_until_ready(jax.device_put(arrays))
    function = program(case.split("-")[0])
    probe, _, stable = compile_mode(jax, function, inputs, "native")
    native_structure = structure(probe.as_text())
    eligible = {name: row["role"] for name, row in native_structure.items()
                if partition_count(row) > 1}
    if not eligible or any(native_structure[name]["kind"] != "fusion" for name in eligible):
        raise ValueError(f"Expected individually addressable partitioned fusions: {eligible}")
    configs = {"native": ("native", None), "pass-off": ("pass-off", None)}
    configs.update({name: ("target-off", name) for name in eligible})
    rng = random.Random(65321 + process)
    order = list(configs)
    rng.shuffle(order)
    output.mkdir(parents=True)
    executables = {}
    for label in order:
        mode, target = configs[label]
        executable, _, source = compile_mode(jax, function, inputs, mode, target)
        if source != stable:
            raise ValueError("Input StableHLO differs")
        hlo = executable.as_text()
        (output / f"{label}.hlo").write_text(hlo)
        kernels = structure(hlo)
        if target and (set(kernels) != set(native_structure)
                       or partition_count(kernels[target]) != 1
                       or any(kernels[name] != row for name, row in native_structure.items() if name != target)):
            raise ValueError(f"Unexpected collateral change for {target}")
        for actual, expected in zip(jax.device_get(executable(*inputs)), reference, strict=True):
            if actual.shape != expected.shape or actual.dtype != np.float32:
                raise ValueError("Output signature changed")
            np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=3e-5)
        executables[label] = executable
    lanes = {**executables, **{alias: executables["native"] for alias in ALIASES}}
    values = {name: [] for name in lanes}
    for step in range(-8, 32):
        order = list(lanes)
        rng.shuffle(order)
        for name in order:
            start = perf_counter_ns()
            jax.block_until_ready(lanes[name](*inputs))
            elapsed = perf_counter_ns() - start
            if step >= 0:
                values[name].append(elapsed)
    (output / "run.json").write_text(json.dumps({"case": case, "process": process, "seed": seed,
        "targets": eligible, "native_structure": native_structure, "timings_ns": values}, indent=2) + "\n")


def summarize(root):
    summary = {}
    for case in CASES:
        rows = [json.loads((root / case / f"p{i}" / "run.json").read_text()) for i in range(5)]
        targets = rows[0]["targets"]
        assert all(row["case"] == case and row["process"] == i and row["targets"] == targets
                   for i, row in enumerate(rows))
        per = [{key: median(values) for key, values in row["timings_ns"].items()} for row in rows]
        floor = quantiles([abs(median(row[a] - row[b] for row in per))
                           for a, b in CALIBRATION_PAIRS], n=20, method="inclusive")[-1]
        effects = {}
        for label in (*targets, "pass-off"):
            paired = [row[label] - row["native"] for row in per]
            delta = median(paired)
            effects[label] = {"ns": delta, "paired_ns": paired, "resolved": abs(delta) > floor}
        summary[case] = {"targets": targets, "floor_ns": floor, "effects": effects}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--process", type=int, choices=range(5), default=0)
    parser.add_argument("--audit-timing", action="store_true",
                        help="New cohort: audit the very instances used for localization timing")
    args = parser.parse_args()
    if args.audit_timing and not args.case:
        parser.error("Use linked_timing --summarize for the new protocol")
    if args.case:
        if args.audit_timing:
            from fusionscope.cc2027.linked_timing import run as linked_run

            linked_run(args.case, None, args.out, args.process, all_candidates=True)
        else:
            run(args.case, args.process, args.out)
    else:
        (args.out / "summary.json").write_text(json.dumps(summarize(args.out), indent=2) + "\n")


if __name__ == "__main__":
    main()
