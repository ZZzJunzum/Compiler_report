"""Audit XLA CPU partition interventions at a selected auxiliary output."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import median, quantiles
from time import perf_counter_ns

from fusionscope.hlo import Module, REF, kernel_structure
from fusionscope.ispass2027.compiler_audit import artifact_sets, changes, functions, signatures


SHAPES = {"small": (4, 160), "medium": (288, 160), "large": (1536, 1024)}
FAMILIES = ("moments", "maxabs")
READOUTS = ("light", "heavy")
CASES = tuple(f"{family}-{shape}-{readout}" for family in FAMILIES
              for shape in SHAPES for readout in READOUTS)
MODES = ("native", "target-off", "pass-off")
MODEL_CASES = ("bert-ffn-s16", "bert-ffn-s64", "bert-ffn-s128",
               "bert-attention-s16", "bert-attention-s64", "bert-attention-s128", "resnet18-b1")
ALIASES = ("alias-a", "alias-b", "alias-c")
OVERRIDE = "FUSIONSCOPE_CPU_PARTITION"
PASS = "cpu-parallel-task-assigner"
CALIBRATION_PAIRS = (("native", "alias-a"), ("alias-b", "alias-c"),
                     ("alias-a", "alias-b"), ("alias-c", "native"),
                     ("alias-a", "alias-c"), ("alias-b", "native"))


def reduction_candidates(text):
    """Find entry reduction fusions exclusive to the auxiliary output slice."""
    module = Module(text)
    entry = {op.name: op for op in module.comps[module.entry]}
    root = next(op for op in entry.values() if op.root)
    if root.kind != "tuple" or len(REF.findall(root.operands)) < 2:
        return []
    candidates = []
    for row in kernel_structure(text):
        if row["role"] != "observer" or row["kind"] != "fusion":
            continue
        called = re.search(r"\bcalls=%([\w.$-]+)", entry[row["name"]].attrs)
        if called and any(op.kind == "reduce" for op in module.comps[called[1]]):
            candidates.append(row["name"])
    return candidates


def select_target(text):
    """Require one auxiliary-only entry fusion containing a reduction."""
    candidates = reduction_candidates(text)
    if len(candidates) != 1:
        raise ValueError(f"Expected one auxiliary-only reduction fusion, found {candidates}")
    return candidates[0]


def program(family):
    import jax
    import jax.numpy as jnp

    def request(primary, samples, gain, offset):
        main = jnp.maximum(primary * 1.125 + 0.25, 0)
        main = (main + 0.0625) * (main - 0.125) + primary
        a = samples * gain + offset
        if family == "maxabs":
            return main, jnp.max(jnp.abs(a), axis=1)
        zero = jnp.float32(0)
        return (main, *jax.lax.reduce((a, jnp.square(a)), (zero, zero),
                                     lambda x, y: (x[0] + y[0], x[1] + y[1]), (1,)))

    return request


def test_inputs(case, process):
    import numpy as np

    family, size, readout = case.split("-")
    rows, width = SHAPES[size]
    seed = 71103 + process
    rng = np.random.default_rng(seed)
    samples = rng.standard_normal((rows, width), dtype=np.float32)
    gain = rng.uniform(0.375, 1.125, width).astype(np.float32)
    offset = rng.uniform(-0.5, 0.5, width).astype(np.float32)
    primary = rng.standard_normal((4, 128) if readout == "light" else (1536, 1024),
                                  dtype=np.float32)
    main = np.maximum(primary * np.float32(1.125) + np.float32(.25), 0)
    main = (main + np.float32(.0625)) * (main - np.float32(.125)) + primary
    a = samples.astype(np.float64) * gain + offset
    auxiliary = ((np.max(np.abs(a), axis=1),) if family == "maxabs"
                 else (a.sum(axis=1), np.square(a).sum(axis=1)))
    return seed, (primary, samples, gain, offset), (main, *auxiliary)


def compile_mode(jax, function, inputs, mode, target=None, dump=None, *, cap=1):
    jax.clear_caches()
    options = {}
    if dump is not None:
        options.update(xla_dump_to=str(dump.resolve()), xla_dump_hlo_as_text=True,
                       xla_dump_hlo_pass_re=PASS)
    if mode == "pass-off":
        options["xla_disable_hlo_passes"] = PASS
    start = perf_counter_ns()
    lowered = jax.jit(function).lower(*inputs)
    if mode == "target-off":
        os.environ[OVERRIDE] = f"{target}:{cap}"
    try:
        executable = lowered.compile(compiler_options=options)
    finally:
        if mode == "target-off":
            del os.environ[OVERRIDE]
    build = perf_counter_ns() - start
    return executable, build, str(lowered.compiler_ir(dialect="stablehlo"))


def structure(text):
    return {row["name"]: row for row in kernel_structure(text)}


def partition_count(row):
    return math.prod(row["partitions"])


def model_request(case, assets):
    from fusionscope.ispass2027.cross_backend import load
    import jax
    import numpy as np

    inputs, framework, make, provenance = load(case, assets, 0)
    logits, sites = jax.device_get(jax.jit(make("diagnostic"))(*inputs))
    np.testing.assert_allclose(logits, framework, atol=3e-4, rtol=3e-4)
    counts = [np.count_nonzero(site > 0, axis=-1).reshape(-1) for site in sites]
    return provenance, inputs, make("J"), (logits, *counts)


def run(args):
    import jax
    import jaxlib
    import numpy as np

    if jax.default_backend() != "cpu" or OVERRIDE in os.environ or "FUSIONSCOPE_CPU_PARTITION_POLICY" in os.environ:
        raise ValueError("Use CPU with no preset experiment overrides")
    jax.config.update("jax_enable_compilation_cache", False)
    args.out.mkdir(parents=True)
    is_model = args.case in MODEL_CASES
    if is_model:
        provenance, inputs, function, reference = model_request(args.case, args.assets)
    else:
        seed, host_inputs, reference = test_inputs(args.case, args.process)
        provenance = {"seed": seed}
        inputs = jax.device_put(host_inputs)
        function = program(args.case.split("-")[0])
    inputs = jax.block_until_ready(inputs)
    probe, probe_build_ns, _ = compile_mode(jax, function, inputs, "native")
    probe_hlo = probe.as_text()
    (args.out / "probe.hlo").write_text(probe_hlo)
    start = perf_counter_ns()
    candidates = reduction_candidates(probe_hlo)
    selection_ns = perf_counter_ns() - start
    if len(candidates) != 1:
        if not is_model:
            raise ValueError(f"Expected one auxiliary-only reduction fusion, found {candidates}")
        record = {"case": args.case, "process": args.process, "candidates": candidates,
                  "probe_build_ns": probe_build_ns, "selection_ns": selection_ns,
                  **provenance, "affinity": sorted(os.sched_getaffinity(0))}
        (args.out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        return
    target, = candidates
    order = list(MODES)
    rng = random.Random(91281 + args.process)
    rng.shuffle(order)
    executables, build, stable, kernels, checks, temp = {}, {}, {}, {}, {}, {}
    for mode in order:
        dest = args.out / "compiler" / mode if args.audit else None
        executable, build[mode], stable[mode] = compile_mode(jax, function, inputs, mode, target, dest)
        executables[mode] = executable
        hlo = executable.as_text()
        kernels[mode] = structure(hlo)
        temp[mode] = executable.memory_analysis().temp_size_in_bytes
        (args.out / f"{mode}.hlo").write_text(hlo)
        actual = jax.device_get(executable(*inputs))
        error = []
        for index, (got, expected) in enumerate(zip(actual, reference, strict=True)):
            dtype = np.int32 if is_model and index > 0 else np.float32
            if got.dtype != dtype or got.shape != expected.shape:
                raise ValueError(f"Bad output signature in {mode}")
            if dtype == np.int32:
                np.testing.assert_array_equal(got, expected)
            else:
                rtol, atol = (3e-4, 3e-4) if is_model else (3e-5, 2e-4)
                np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)
            error.append(float(np.max(np.abs(got - expected))))
        checks[mode] = error
    for mode in MODES:
        if stable[mode] != stable["native"]:
            raise ValueError(f"StableHLO differs for {mode}")
    native, scoped, disabled = (kernels[m] for m in MODES)
    if native != structure(probe_hlo):
        raise ValueError("Target discovery and native replay compiled differently")
    if set(native) != set(scoped) or any(native[k] != scoped[k] for k in native if k != target):
        raise ValueError("A non-target entry kernel changed during the scoped intervention")
    if partition_count(scoped[target]) != 1 or any(partition_count(x) != 1 for x in disabled.values()):
        raise ValueError("Expected one target task and no partitions after disabling the pass")
    (args.out / "input.mlir").write_text(stable["native"])
    stable_hash = hashlib.sha256(stable["native"].encode()).hexdigest()
    record = {"case": args.case, "process": args.process, **provenance, "target": target,
              "probe_build_ns": probe_build_ns, "selection_ns": selection_ns,
              "jax": jax.__version__, "jaxlib": jaxlib.__version__, "numpy": np.__version__,
              "affinity": sorted(os.sched_getaffinity(0)), "stablehlo_sha256": stable_hash,
              "kernels": kernels, "build_ns": build, "planned_temp_bytes": temp,
              "validation_max_abs_error": checks, "warmup": args.warmup, "rounds": args.rounds}
    if args.audit:
        reports = {mode: artifact_sets(args.out / "compiler" / mode) for mode in MODES}
        record["audit"] = {mode: {"objects_and_reports": changes(signatures(reports["native"]),
                                                                  signatures(reports[mode])),
                                  "functions": changes(functions(reports["native"]), functions(reports[mode]))}
                           for mode in MODES[1:]}
    elif not args.smoke:
        lanes = {**executables, **{name: executables["native"] for name in ALIASES}}
        samples = {name: [] for name in lanes}
        for index in range(-args.warmup, args.rounds):
            lane_order = list(lanes)
            rng.shuffle(lane_order)
            for key in lane_order:
                start = perf_counter_ns()
                jax.block_until_ready(lanes[key](*inputs))
                duration = perf_counter_ns() - start
                if index >= 0:
                    samples[key].append(duration)
        record["timings_ns"] = samples
    (args.out / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def summarize(root, processes, affinities=("one", "four")):
    summary = {}
    for affinity in affinities:
        summary[affinity] = {}
        for case in CASES:
            folder = root / affinity / case
            records = [json.loads((folder / f"p{i}" / "run.json").read_text()) for i in range(processes)]
            assert all(r["process"] == i and r["case"] == case and r["kernels"] == records[0]["kernels"]
                       and r["affinity"] == records[0]["affinity"] for i, r in enumerate(records))
            rows = [{key: median(vals) for key, vals in r["timings_ns"].items()} for r in records]
            assert all(set(r["timings_ns"]) == set((*MODES, *ALIASES))
                       and all(len(vals) == r["rounds"] for vals in r["timings_ns"].values()) for r in records)
            floor = quantiles([abs(median(row[a] - row[b] for row in rows))
                               for a, b in CALIBRATION_PAIRS], n=20, method="inclusive")[-1]
            deltas = {}
            for a, b in (("target-off", "native"), ("pass-off", "native"), ("pass-off", "target-off")):
                paired = [r[a] - r[b] for r in rows]
                effect = median(paired)
                deltas[a + "_minus_" + b] = {"ns": effect, "paired_ns": paired,
                                            "resolved": abs(effect) > floor}
            first, second, third = deltas.values()
            summary[affinity][case] = {
                "target": records[0]["target"], "kernels": records[0]["kernels"], "alias_floor_ns": floor,
                "direction_reversal": first["resolved"] and second["resolved"] and first["ns"] * second["ns"] < 0,
                "collateral_delta_resolved": third["resolved"], "deltas": deltas,
                "median_ns": {mode: median(r[mode] for r in rows) for mode in MODES},
                "build_ns": {mode: median(r["build_ns"][mode] for r in records) for mode in MODES},
                "planned_temp_bytes": records[0]["planned_temp_bytes"],
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=(*CASES, *MODEL_CASES))
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--process", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--audit-timing", action="store_true",
                      help="New cohort: audit and time the same compiled executable instances")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--summarize", type=int)
    parser.add_argument("--target", action="append", help="Explicit entry fusion(s); --audit-timing only")
    parser.add_argument("--scoped-only", action="store_true", help="Omit global control; --audit-timing only")
    args = parser.parse_args()
    if (args.target or args.scoped_only) and not args.audit_timing:
        parser.error("--target and --scoped-only require --audit-timing")
    if args.summarize:
        (args.out / "summary.json").write_text(json.dumps(summarize(args.out, args.summarize), indent=2) + "\n")
    elif args.case and args.process >= 0 and args.rounds >= 1 and args.warmup >= 0:
        if args.case in MODEL_CASES and args.assets is None:
            parser.error("Model cases require --assets")
        if args.audit_timing:
            from fusionscope.cc2027.linked_timing import run as linked_run

            linked_run(args.case, args.assets, args.out, args.process, candidates=args.target,
                       scoped_only=args.scoped_only, warmup=args.warmup, rounds=args.rounds)
        else:
            run(args)
    else:
        parser.error("Provide a workload and a valid timing configuration")


if __name__ == "__main__":
    main()
