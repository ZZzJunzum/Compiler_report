"""Measure a four-cell task-assignment intervention with two partitioned fusions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

from fusionscope.cc2027.partition_probe import (
    ALIASES, OVERRIDE, compile_mode, partition_count, program, structure, test_inputs,
)
from fusionscope.ispass2027.compiler_audit import artifact_sets, changes, functions, signatures


CASES = {
    "moments-medium-heavy": ("multiply_reduce_fusion", "multiply_add_fusion"),
    "moments-large-heavy": ("multiply_reduce_fusion", "multiply_add_fusion"),
    "maxabs-large-light": ("add_abs_fusion", "wrapped_reduce-window"),
}
MODES = ("native", "a", "b", "both")
WARMUP, ROUNDS, PROCESSES = 12, 48, 9


def run(args):
    import jax
    import numpy as np

    if jax.default_backend() != "cpu" or OVERRIDE in os.environ or "FUSIONSCOPE_CPU_PARTITION_POLICY" in os.environ:
        raise ValueError("Use XLA CPU with no task-assignment overrides")
    if len(os.sched_getaffinity(0)) != 4:
        raise ValueError("Use the assigned four-core affinity")
    jax.config.update("jax_enable_compilation_cache", False)
    seed, host, reference = test_inputs(args.case, 100 + args.process)
    inputs = jax.block_until_ready(jax.device_put(host))
    function = program(args.case.split("-")[0])
    a_name, b_name = CASES[args.case]
    choices = {"native": ("native", None, set()),
               "a": ("target-off", a_name, {a_name}),
               "b": ("target-off", b_name, {b_name}),
               "both": ("pass-off", None, {a_name, b_name})}
    args.out.mkdir(parents=True)
    rng = random.Random(29711 + args.process)
    order = list(MODES)
    rng.shuffle(order)
    executables, kernels, stable, errors = {}, {}, {}, {}
    for lane in order:
        mode, target, _ = choices[lane]
        destination = args.out / "compiler" / lane if args.audit else None
        executable, _, stable[lane] = compile_mode(jax, function, inputs, mode, target, destination)
        executables[lane] = executable
        hlo = executable.as_text()
        kernels[lane] = structure(hlo)
        (args.out / f"{lane}.hlo").write_text(hlo)
        errors[lane] = []
        for actual, expected in zip(jax.device_get(executable(*inputs)), reference, strict=True):
            if actual.dtype != np.float32 or actual.shape != expected.shape:
                raise ValueError(f"Output signature changed for {lane}")
            np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=3e-5)
            errors[lane].append(float(np.max(np.abs(actual - expected))))
    native = kernels["native"]
    if {n for n, row in native.items() if partition_count(row) > 1} != {a_name, b_name}:
        raise ValueError("The pair must comprise all native partitioned fusions")
    for lane in MODES:
        changed = choices[lane][2]
        expected = {n: {**row, "partitions": []} if n in changed else row for n, row in native.items()}
        if stable[lane] != stable["native"] or kernels[lane] != expected:
            raise ValueError(f"Unmatched StableHLO or task assignments in {lane}")
    (args.out / "input.mlir").write_text(stable["native"])
    record = {"case": args.case, "process": args.process, "seed": seed,
              "affinity": sorted(os.sched_getaffinity(0)), "targets": [a_name, b_name],
              "kernels": kernels, "reference_errors": errors,
              "stablehlo_sha256": hashlib.sha256(stable["native"].encode()).hexdigest()}
    if args.audit:
        record["audit"] = audit(args.out, choices)
    else:
        lanes = {**executables, **{alias: executables["native"] for alias in ALIASES}}
        rounds = {key: [] for key in lanes}
        for repetition in range(-WARMUP, ROUNDS):
            round_order = list(lanes)
            rng.shuffle(round_order)
            for key in round_order:
                start = perf_counter_ns()
                jax.block_until_ready(lanes[key](*inputs))
                elapsed = perf_counter_ns() - start
                if repetition >= 0:
                    rounds[key].append(elapsed)
        record["timings_ns"] = rounds
    (args.out / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def audit(folder, choices):
    files = {mode: artifact_sets(folder / "compiler" / mode) for mode in MODES}
    compiled_functions = {lane: functions(paths) for lane, paths in files.items()}
    artifact_hashes = {lane: signatures(paths) for lane, paths in files.items()}
    result = {}
    for mode in MODES[1:]:
        delta = changes(compiled_functions["native"], compiled_functions[mode])
        all_deltas = changes(artifact_hashes["native"], artifact_hashes[mode])
        changed_objects = {key for key in all_deltas if key.endswith(".o")}
        changed_fusions = choices[mode][2]
        normalized = lambda names: {name.replace("-", "_") for name in names}
        if normalized(delta) != normalized(changed_fusions) or len(changed_objects) != len(changed_fusions):
            raise ValueError(f"Artifact scope differs for {mode}: {list(delta)}, {sorted(changed_objects)}")
        result[mode] = {"functions": sorted(delta), "objects": sorted(changed_objects)}
    return result


def independent_codegen(folder):
    files = {mode: artifact_sets(folder / "compiler" / mode) for mode in MODES}
    function_hashes = {lane: functions(paths) for lane, paths in files.items()}
    object_hashes = {
        lane: {name: digest for name, digest in signatures(paths).items() if name.endswith(".o")}
        for lane, paths in files.items()
    }

    def check(hashes):
        native, a, b, both = (hashes[lane] for lane in MODES)
        if not (native.keys() == a.keys() == b.keys() == both.keys()):
            return False
        for name, baseline in native.items():
            if a[name] != baseline and b[name] != baseline:
                return False
            if both[name] != (a[name] if a[name] != baseline else b[name]):
                return False
        return True

    return {"llvm": check(function_hashes), "objects": check(object_hashes)}


def summarize(root):
    summary = {}
    for case, (a_name, b_name) in CASES.items():
        folder = root / "timing" / case
        audit_dir = root / "audit" / case
        records = [json.loads((folder / f"p{i}" / "run.json").read_text()) for i in range(PROCESSES)]
        code = json.loads((audit_dir / "run.json").read_text())
        if code["audit"] != audit(audit_dir, {"a": ("", "", {a_name}), "b": ("", "", {b_name}),
                                             "both": ("", "", {a_name, b_name})}):
            raise ValueError(f"Archived compiler audit differs for {case}")
        for i, row in enumerate(records):
            mlir = folder / f"p{i}" / "input.mlir"
            if (row["case"] != case or row["process"] != i or row["seed"] != 71203 + i
                    or row["kernels"] != code["kernels"] or row["affinity"] != code["affinity"]
                    or row["stablehlo_sha256"] != hashlib.sha256(mlir.read_bytes()).hexdigest()
                    or set(row["timings_ns"]) != set((*MODES, *ALIASES))
                    or any(len(values) != ROUNDS for values in row["timings_ns"].values())):
                raise ValueError(f"Inconsistent factorial timing run for {case}/{i}")
        medians = [{key: median(values) for key, values in row["timings_ns"].items()} for row in records]
        sham = []
        for plus, minus0, minus1 in ((0, 1, 2), (1, 0, 2), (2, 0, 1)):
            sham.append(median(r["native"] + r[ALIASES[plus]] - r[ALIASES[minus0]] - r[ALIASES[minus1]]
                               for r in medians))
        floor = max(map(abs, sham))
        effects = {
            "a_given_native_b": [r["a"] - r["native"] for r in medians],
            "a_given_serial_b": [r["both"] - r["b"] for r in medians],
            "b_given_native_a": [r["b"] - r["native"] for r in medians],
            "b_given_serial_a": [r["both"] - r["a"] for r in medians],
            "joint": [r["both"] - r["native"] for r in medians],
            "interaction": [r["both"] - r["a"] - r["b"] + r["native"] for r in medians],
        }
        effect = median(effects["interaction"])
        agreement = sum(v * effect > 0 for v in effects["interaction"])
        summary[case] = {"affinity": code["affinity"], "targets": code["targets"], "shams_ns": sham,
                         "floor_ns": floor, "audit": code["audit"], "effects_ns": effects,
                         "independent_codegen": independent_codegen(audit_dir),
                         "medians_ns": {key: median(values) for key, values in effects.items()},
                         "sign_agreement": agreement, "resolved": abs(effect) > floor and agreement >= 7}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--process", type=int, choices=range(PROCESSES), default=0)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.case:
        run(args)
    else:
        print(json.dumps(summarize(args.out), indent=2))
