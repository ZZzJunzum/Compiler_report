"""Controlled study of exact count grouping as the number of observers grows."""

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import time

import numpy as np

KINDS = ("independent", "chain", "gated")
SHAPES = ((64, 128), (256, 512), (1024, 768))
SITES = (2, 4, 8)
METHODS = ("V0", "S", "J", "G", "T", "policy")
CONFIRM_KINDS = ("independent-square", "independent-clipped", "residual-heldout")
CONFIRM_SHAPES = ((512, 512), (1536, 640))
CONFIRM_SITES = (4, 8)
POLICY_MIN_ELEMENTS = 1024 * 768


def conditions(panel):
    if panel == "confirmation":
        return itertools.product(CONFIRM_KINDS, CONFIRM_SHAPES, CONFIRM_SITES)
    return itertools.product(KINDS, SHAPES, SITES)


def choose_schedule(kind, shape, sites):
    return "G" if kind.startswith("independent") and sites == 8 and math.prod(shape) >= POLICY_MIN_ELEMENTS else "J"
ALIASES = ("J", "J-aa1", "J-aa2", "J-aa3")
SEEDS = (20261123, 20261124, 20261125)


def workload(kind, key):
    import jax.numpy as jnp

    from fusionscope.ispass2027.grouped_counts import counts

    def forward(x, weights, biases):
        sites = []
        hidden = x
        independent = kind.startswith("independent")
        for weight, bias in zip(weights, biases, strict=True):
            base = x if independent else hidden
            value = base * weight + bias
            if kind == "independent-square":
                value = value * value - jnp.float32(0.5)
            elif kind == "independent-clipped":
                value = jnp.clip(value, -0.75, 0.75)
            elif kind == "residual-heldout":
                value = value + x * jnp.float32(0.25)
            sites.append(value)
            if kind == "gated":
                hidden = jnp.maximum(value, 0) * jnp.float32(0.5) + x * jnp.float32(0.5)
            else:
                hidden = jnp.maximum(value, 0)
        main = (sum(sites) / len(sites)) if independent else hidden + x
        if key == "V0":
            return (main,)
        if key == "diagnostic":
            return main, sites
        return main, *counts(tuple(sites), key)

    return forward


def hlo_evidence(executable, rows, width):
    from fusionscope.hlo import Module, kernel_structure

    text = executable.as_text()
    module = Module(text)
    entry = module.comps[module.entry]
    mask_type = re.compile(rf"^(s32|pred)\[{rows},{width}\]")
    memory = executable.memory_analysis()
    return {
        "hlo_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "planned_temp_bytes": memory.temp_size_in_bytes,
        "full_size_mask_exports": sum(
            bool(mask_type.match(op.shape)) and op.kind in ("fusion", "convert")
            and "convert" in op.name for op in entry
        ),
        "partitioned_observer_fusions": {
            op["name"]: math.prod(op["partitions"])
            for op in kernel_structure(text) if op["role"] == "observer" and op["partitions"]
        },
    }, text


def worker(output, index, rounds, panel):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jaxlib

    jax.config.update("jax_enable_compilation_cache", False)
    output.mkdir(parents=True, exist_ok=False)
    rows_out = []
    rng = random.Random(14503 + index)
    grid = list(conditions(panel))
    methods = METHODS if panel == "confirmation" else METHODS[:-1]
    rng.shuffle(grid)
    for kind, (rows, width), sites in grid:
        shape = (rows, width)
        random_values = np.random.default_rng(SEEDS[index % len(SEEDS)] + rows + width + sites)
        inputs = jax.device_put((
            random_values.standard_normal(shape, dtype=np.float32),
            tuple(random_values.uniform(0.5, 1.25, width).astype(np.float32) for _ in range(sites)),
            tuple(random_values.standard_normal(width, dtype=np.float32) for _ in range(sites)),
        ))
        main, raw = jax.jit(workload(kind, "diagnostic"))(*inputs)
        expected = [np.count_nonzero(np.asarray(array) > 0, axis=-1).astype(np.int32) for array in raw]
        build_order = list(methods)
        rng.shuffle(build_order)
        compiled, build, ir, artifacts = {}, {}, {}, {}
        case = f"{kind}-{rows}x{width}-k{sites}"
        for key in build_order:
            jax.clear_caches()
            start = time.perf_counter_ns()
            selected = choose_schedule(kind, shape, sites) if key == "policy" else key
            executable = jax.jit(workload(kind, selected)).lower(*inputs).compile()
            build[key] = time.perf_counter_ns() - start
            actual = jax.block_until_ready(executable(*inputs))
            np.testing.assert_allclose(actual[0], main, atol=3e-5, rtol=3e-5)
            if key != "V0":
                for result, target in zip(actual[1:], expected, strict=True):
                    if result.dtype != target.dtype:
                        raise ValueError(f"Wrong observer dtype for {case}/{key}")
                    np.testing.assert_array_equal(result, target)
            compiled[key] = executable
            ir[key], artifacts[key] = hlo_evidence(executable, rows, width)
        lanes = {**compiled, **{alias: compiled["J"] for alias in ALIASES[1:]}}
        timing = {key: [] for key in lanes}
        orders = []
        for repetition in range(-6, rounds):
            order = list(lanes)
            rng.shuffle(order)
            for key in order:
                start = time.perf_counter_ns()
                jax.block_until_ready(lanes[key](*inputs))
                elapsed = time.perf_counter_ns() - start
                if repetition >= 0:
                    timing[key].append(elapsed)
            if repetition >= 0:
                orders.append(order)

        if index == 0:
            folder = output / "hlo" / case
            folder.mkdir(parents=True)
            for key, text in artifacts.items():
                (folder / f"{key}.hlo").write_text(text)
        rows_out.append({
            "case": case, "kind": kind, "rows": rows, "width": width, "sites": sites,
            "policy_choice": choose_schedule(kind, shape, sites) if panel == "confirmation" else None,
            "build_ns": build, "build_order": build_order, "timing_ns": timing, "timing_orders": orders,
            "hlo": ir,
        })
    manifest = {"jax": jax.__version__, "jaxlib": jaxlib.__version__, "host": platform.node(),
                "affinity": sorted(os.sched_getaffinity(0)), "process": index, "rounds": rounds,
                "seed_base": SEEDS[index % len(SEEDS)], "panel": panel, "cases": rows_out}
    (output / "measurements.json").write_text(json.dumps(manifest, indent=2) + "\n")


def summarize(root, processes, panel="development"):
    groups = {}
    expected_cases = {f"{k}-{r}x{w}-k{s}" for k, (r, w), s in conditions(panel)}
    methods = METHODS if panel == "confirmation" else METHODS[:-1]
    for path in sorted(root.glob("*/*/measurements.json")):
        run = json.loads(path.read_text())
        if run.get("panel", "development") != panel:
            raise ValueError(f"Wrong benchmark panel: {path}")
        if {x["case"] for x in run["cases"]} != expected_cases or len(run["cases"]) != len(expected_cases):
            raise ValueError(f"Incomplete matrix: {path}")
        affinity = tuple(run["affinity"])
        by_process = groups.setdefault(affinity, {})
        if run["process"] in by_process:
            raise ValueError(f"Duplicate independent process: {path}")
        by_process[run["process"]] = {record["case"]: record for record in run["cases"]}
    if sorted(map(len, groups)) != [1, 4] or any(set(g) != set(range(processes)) for g in groups.values()):
        raise ValueError("Require one and four CPUs and all declared process indexes")

    records = []
    for affinity, runs in sorted(groups.items()):
        for case in sorted(expected_cases):
            raw = [r[case] for r in runs.values()]
            medians = [{name: statistics.median(samples) for name, samples in r["timing_ns"].items()} for r in raw]

            def delta(a, b):
                return statistics.median(x[a] - x[b] for x in medians)

            shams = [abs(delta(a, b)) for a, b in itertools.combinations(ALIASES, 2)]
            floor = statistics.quantiles(shams, n=20, method="inclusive")[-1]
            cold = {}
            for key in methods:
                cold[key] = statistics.median(
                    (r["build_ns"][key] + 1000 * m[key]) / (r["build_ns"]["J"] + 1000 * m["J"])
                    for r, m in zip(raw, medians, strict=True)
                )
            records.append({
                **{key: raw[0][key] for key in ("case", "kind", "rows", "width", "sites")},
                "affinity": affinity, "processes": processes, "aa_floor_ns": floor,
                **({"policy_choice": raw[0]["policy_choice"]} if panel == "confirmation" else {}),
                "delta_vs_joint_ns": {key: delta(key, "J") for key in methods},
                "delta_vs_main_ns": {key: delta(key, "V0") for key in methods},
                "cost_ratio_vs_joint_1000": cold,
                "planned_temp_bytes": {key: raw[0]["hlo"][key]["planned_temp_bytes"] for key in methods},
                "mask_exports": {key: raw[0]["hlo"][key]["full_size_mask_exports"] for key in methods},
                "partitioned_observer_fusions": {key: raw[0]["hlo"][key]["partitioned_observer_fusions"]
                                                  for key in methods},
            })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--process", type=int)
    action.add_argument("--summarize", type=int, metavar="PROCESSES")
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--panel", choices=("development", "confirmation"), default="development")
    args = parser.parse_args()
    if args.process is not None:
        if args.process < 0 or args.rounds <= 0:
            parser.error("Require a nonnegative process index and positive rounds")
        worker(args.out, args.process, args.rounds, args.panel)
    else:
        with (args.out / "summary.json").open("x") as stream:
            json.dump(summarize(args.out, args.summarize, args.panel), stream, indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
