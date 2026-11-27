"""Measure partial task caps against the same native eight-core executable."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import random
from statistics import median
from time import perf_counter_ns

from fusionscope.cc2027.partition_probe import ALIASES, CALIBRATION_PAIRS, compile_mode, model_request
from fusionscope.cc2027.partition_probe import partition_count, program, select_target, structure, test_inputs
from fusionscope.ispass2027.compiler_audit import artifact_sets, changes, functions, signatures

CASES = {
    "moments-medium-light": None,
    "moments-medium-heavy": None,
    "moments-large-heavy": None,
    "maxabs-large-heavy": "wrapped_reduce-window",
    "bert-attention-s128": None,
    "resnet18-b1": None,
}
MODES = ("native", "cap1", "cap2", "cap4", "cap8")
PROCESSES, WARMUP, ROUNDS = 5, 10, 48


def save(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def audit(folder, target):
    files = {mode: artifact_sets(folder / "compiler" / mode) for mode in MODES}
    native_func = functions(files["native"])
    native_hash = signatures(files["native"])
    result = {}
    for mode in MODES[1:]:
        changed_functions = sorted(changes(native_func, functions(files[mode])))
        changed_objects = [key for key in changes(native_hash, signatures(files[mode])) if key.endswith(".o")]
        if ({key.replace("-", "_") for key in changed_functions} - {target.replace("-", "_")}
                or len(changed_functions) != len(changed_objects)):
            raise ValueError(f"Unscoped code for {target}/{mode}")
        result[mode] = {"functions": changed_functions, "objects": changed_objects}
    return result


def run(case, root, assets, process, capture):
    import jax
    import numpy as np

    if jax.default_backend() != "cpu" or len(os.sched_getaffinity(0)) != 8:
        raise ValueError("Use eight physical CPU cores")
    jax.config.update("jax_enable_compilation_cache", False)
    model = case.startswith(("bert-", "resnet"))
    if model:
        provenance, inputs, function, reference = model_request(case, assets)
    else:
        seed, inputs, reference = test_inputs(case, process)
        provenance, function = {"seed": seed}, program(case.split("-")[0])
    inputs = jax.block_until_ready(jax.device_put(inputs))
    probe, _, stable = compile_mode(jax, function, inputs, "native")
    probe_hlo = probe.as_text()
    target = CASES[case] or select_target(probe_hlo)
    before = structure(probe_hlo)
    native_tasks = partition_count(before[target])

    root.mkdir(parents=True)
    rng = random.Random(31815 + process)
    order = list(MODES)
    rng.shuffle(order)
    executables, kernels, builds = {}, {}, {}
    for mode in order:
        cap = None if mode == "native" else int(mode[3:])
        executable, builds[mode], source = compile_mode(
            jax, function, inputs, "native" if cap is None else "target-off", target,
            root / "compiler" / mode if capture else None, cap=cap or 1,
        )
        hlo = executable.as_text()
        actual = structure(hlo)
        tasks = partition_count(actual[target])
        if (source != stable or actual.keys() != before.keys()
                or any(row != before[key] for key, row in actual.items() if key != target)
                or tasks > min(native_tasks, cap or native_tasks)
                or (cap is None and actual != before)):
            raise ValueError(f"Invalid intervention for {case}/{mode}")
        for got, expected in zip(jax.device_get(executable(*inputs)), reference, strict=True):
            if got.shape != expected.shape:
                raise ValueError(f"Wrong result shape in {case}/{mode}")
            if np.issubdtype(expected.dtype, np.integer):
                if got.dtype != np.int32:
                    raise ValueError(f"Wrong count dtype in {case}/{mode}")
                np.testing.assert_array_equal(got, expected)
            else:
                if got.dtype != np.float32:
                    raise ValueError(f"Wrong numerical dtype in {case}/{mode}")
                rtol, atol = (3e-4, 3e-4) if model else (3e-5, 2e-4)
                np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)
        (root / f"{mode}.hlo").write_text(hlo)
        executables[mode], kernels[mode] = executable, actual
    (root / "input.mlir").write_text(stable)
    result = {"case": case, "process": process, "target": target, "kernels": kernels,
              "affinity": sorted(os.sched_getaffinity(0)), "build_ns": builds,
              "stablehlo_sha256": hashlib.sha256(stable.encode()).hexdigest(), **provenance}
    if capture:
        result["audit"] = audit(root, target)
    else:
        executables.update({key: executables["native"] for key in ALIASES})
        samples = {key: [] for key in executables}
        for i in range(-WARMUP, ROUNDS):
            order = list(executables)
            rng.shuffle(order)
            for mode in order:
                start = perf_counter_ns()
                jax.block_until_ready(executables[mode](*inputs))
                elapsed = perf_counter_ns() - start
                if i >= 0:
                    samples[mode].append(elapsed)
        result["timings_ns"] = samples
    save(root / "run.json", result)


def check_archived_inputs(folder, record):
    digest = hashlib.sha256((folder / "input.mlir").read_bytes()).hexdigest()
    if digest != record["stablehlo_sha256"]:
        raise ValueError(f"StableHLO digest differs in {folder}")
    for mode in MODES:
        hlo = structure((folder / f"{mode}.hlo").read_text())
        if hlo != record["kernels"][mode]:
            raise ValueError(f"Optimized HLO differs in {folder}/{mode}")


def summarize(root):
    result = {}
    for case in CASES:
        audit_dir = root / "audit" / case
        record = json.loads((audit_dir / "run.json").read_text())
        if record["case"] != case or len(record["affinity"]) != 8:
            raise ValueError(f"Invalid audit record for {case}")
        check_archived_inputs(audit_dir, record)
        target = record["target"]
        code = audit(audit_dir, target)
        if code != record["audit"]:
            raise ValueError(f"Mismatched code audit for {case}")
        medians = []
        for i in range(PROCESSES):
            path = root / "timing" / case / f"p{i}"
            timing = json.loads((path / "run.json").read_text())
            check_archived_inputs(path, timing)
            samples = timing["timings_ns"]
            if (timing["case"] != case or timing["process"] != i
                    or any(timing[key] != record[key] for key in ("affinity", "target", "kernels", "stablehlo_sha256"))
                    or timing.get("sha256") != record.get("sha256")
                    or set(samples) != set((*MODES, *ALIASES))
                    or any(len(values) != ROUNDS for values in samples.values())):
                raise ValueError(f"Inconsistent timing {case}/{i}")
            medians.append({key: median(values) for key, values in samples.items()})
        floor = max(abs(median(row[a] - row[b] for row in medians)) for a, b in CALIBRATION_PAIRS)
        rows = {}
        for mode in MODES:
            paired = [row[mode] - row["native"] for row in medians]
            delta = median(paired)
            agree = sum(value * delta > 0 for value in paired)
            rows[mode] = {"tasks": partition_count(record["kernels"][mode][target]),
                          "delta_ns": delta, "paired_ns": paired, "same_sign": agree,
                          "resolved": bool(code.get(mode, {}).get("functions")) and abs(delta) > floor and agree >= 4}
        result[case] = {"target": target, "floor_ns": floor, "modes": rows, "code": code}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--process", type=int, choices=range(PROCESSES), default=0)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.case:
        run(args.case, args.out, args.assets, args.process, args.audit)
    else:
        print(json.dumps(summarize(args.out), indent=2))
