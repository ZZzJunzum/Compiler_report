"""Replay identical observation workloads across CPU and CUDA."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from statistics import median, quantiles
from time import perf_counter_ns


SYNTHETIC = {
    "independent-64x128-k2": ("independent", 64, 128, 2),
    "independent-1024x768-k8": ("independent", 1024, 768, 8),
    "independent-clipped-1536x640-k8": ("independent-clipped", 1536, 640, 8),
    "residual-heldout-1536x640-k8": ("residual-heldout", 1536, 640, 8),
}
BERT = {
    f"bert-{sites}-s{length}": (length, sites == "attention")
    for sites in ("ffn", "attention") for length in (16, 64, 128)
}
CASES = (*SYNTHETIC, *BERT, "resnet18-b1")
ALIASES = ("J-aa1", "J-aa2", "J-aa3")
SEEDS = (20261123, 20261124, 20261125)


def methods(case):
    return ("V0", "S", "J", "G", "T") if case in SYNTHETIC or case.startswith("bert-attention-") else ("V0", "S", "J", "P")


def load(case, assets, index):
    import jax
    import numpy as np

    if case in SYNTHETIC:
        from functools import partial
        from fusionscope.ispass2027.grouping_benchmark import workload

        kind, rows, width, sites = SYNTHETIC[case]
        seed = SEEDS[index % len(SEEDS)] + rows + width + sites
        rng = np.random.default_rng(seed)
        inputs = (
            rng.standard_normal((rows, width), dtype=np.float32),
            tuple(rng.uniform(0.5, 1.25, width).astype(np.float32) for _ in range(sites)),
            tuple(rng.standard_normal(width, dtype=np.float32) for _ in range(sites)),
        )
        return jax.device_put(inputs), None, partial(workload, kind), {"synthetic_seed": seed}
    if case in BERT:
        from functools import partial
        from fusionscope.ispass2027.request import fixture, program

        length, attention = BERT[case]
        source = assets / "requests-replication" / f"bert-b4-s{length}.npz"
        make = partial(program, observe_attention=attention)
    else:
        from fusionscope.ispass2027.vision_request import fixture, program as make

        source = assets / "requests-replication" / f"{case}.npz"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    metadata = json.loads(source.with_suffix(".json").read_text())
    if digest != metadata["fixture_sha256"]:
        raise ValueError(f"Fixture hash mismatch: {source}")
    data, reference = fixture(source)
    return data, reference, make, {"file": source.name, "sha256": digest}


def validate(actual, main, expected, key):
    import numpy as np

    predicted = np.asarray(actual[0])
    max_error = float(np.max(np.abs(predicted - main)))
    main_ok = bool(np.allclose(predicted, main, rtol=3e-4, atol=3e-4))
    same = []
    if key != "V0":
        for value, target in zip(actual[1:], expected, strict=True):
            array = np.asarray(value)
            if array.dtype != np.int32 or array.shape != target.shape:
                raise ValueError(f"Bad count contract in {key}: {array.dtype} {array.shape}")
            same.append(int(np.count_nonzero(array != target)))
    return {"main_ok": main_ok, "main_max_abs_error": max_error,
            "count_mismatches": same, "valid": main_ok and not any(same)}


def request_range(cuda, annotation):
    from contextlib import nullcontext

    if not cuda:
        return nullcontext()
    import nvtx

    return nvtx.annotate(annotation, domain="fusionscope")


def run(options):
    os.environ["JAX_PLATFORMS"] = options.backend
    import jax
    import jaxlib
    import numpy as np

    jax.config.update("jax_enable_compilation_cache", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    devices = jax.devices()
    want = "gpu" if options.backend == "cuda" else "cpu"
    if len(devices) != 1 or devices[0].platform != want:
        raise RuntimeError(f"Expected one {want} device, got {devices}")
    inputs, reference, make, provenance = load(options.case, options.assets, options.process)
    for array in jax.tree.leaves(inputs):
        if array.devices() != {devices[0]}:
            raise RuntimeError(f"Unexpected device placement: {array.devices()}")
    observed_main, raw = jax.device_get(jax.jit(make("diagnostic"))(*inputs))
    expected = [np.count_nonzero(np.asarray(x) > 0, axis=-1).reshape(-1) for x in raw]
    reference_ok = reference is None or bool(np.allclose(observed_main, reference, rtol=3e-4, atol=3e-4))

    folder = options.out
    folder.mkdir(parents=True, exist_ok=False)
    rng = random.Random(14503 + options.process)
    order = list(methods(options.case) if options.profile is None else (options.profile,))
    rng.shuffle(order)
    records, executables = {}, {}
    for key in order:
        jax.clear_caches()
        start = perf_counter_ns()
        executable = jax.jit(make(key)).lower(*inputs).compile()
        build = perf_counter_ns() - start
        actual = jax.device_get(executable(*inputs))
        metadata = validate(actual, observed_main, expected, key)
        memory = executable.memory_analysis()
        temp = memory.temp_size_in_bytes if memory is not None else None
        hlo = executable.as_text()
        if hlo and (options.process == 0 or options.profile):
            (folder / f"{key}.hlo").write_text(hlo)
        records[key] = {"build_ns": build, "checks": metadata, "planned_temp_bytes": temp,
                        "hlo_sha256": hashlib.sha256(hlo.encode()).hexdigest() if hlo else None}
        executables[key] = executable

    timing = {}
    if options.profile:
        key = options.profile
        if not records[key]["checks"]["valid"] or not reference_ok:
            raise RuntimeError(f"Profiler variant {key} failed exact output checks: {records[key]}")
        executable = executables[key]
        for _ in range(options.warmup):
            jax.block_until_ready(executable(*inputs))
        with request_range(options.backend == "cuda", "capture"):
            for _ in range(options.rounds):
                with request_range(options.backend == "cuda", "request"):
                    jax.block_until_ready(executable(*inputs))
    else:
        lanes = {**executables, **{alias: executables["J"] for alias in ALIASES}}
        timing = {key: [] for key in lanes}
        orders = []
        for repetition in range(-options.warmup, options.rounds):
            schedule = list(lanes)
            rng.shuffle(schedule)
            for key in schedule:
                start = perf_counter_ns()
                jax.block_until_ready(lanes[key](*inputs))
                elapsed = perf_counter_ns() - start
                if repetition >= 0:
                    timing[key].append(elapsed)
            if repetition >= 0:
                orders.append(schedule)
        (folder / "orders.json").write_text(json.dumps(orders) + "\n")

    result = {
        "case": options.case, "backend": options.backend, "device": str(devices[0]),
        "device_kind": devices[0].device_kind, "host": platform.node(), "jax": jax.__version__,
        "jaxlib": jaxlib.__version__, "matmul_precision": "highest", "process": options.process,
        "rounds": options.rounds, "warmup": options.warmup, "profile": options.profile,
        "reference_ok": reference_ok, "inputs": provenance, "variants": records, "round_ns": timing,
    }
    (folder / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def summarize(root, count):
    results = {}
    for case in CASES:
        paths = sorted((root / "timing" / case).glob("p*/run.json"))
        if len(paths) != count:
            raise ValueError(f"{case}: expected {count} timing records, found {len(paths)}")
        records = [json.loads(path.read_text()) for path in paths]
        if {r["process"] for r in records} != set(range(count)) or any(
            r["profile"] or r["case"] != case or r["backend"] != records[0]["backend"]
            or r["device_kind"] != records[0]["device_kind"] or set(r["variants"]) != set(methods(case))
            or set(r["round_ns"]) != set((*methods(case), *ALIASES))
            or any(len(samples) != r["rounds"] for samples in r["round_ns"].values())
            for r in records
        ):
            raise ValueError(f"Invalid timing cohort: {case}")
        per_process = [{key: median(samples) for key, samples in r["round_ns"].items()} for r in records]
        shams = [abs(median(x["J"] - x[alias] for x in per_process)) for alias in ALIASES]
        valid_joint = all(r["reference_ok"] and r["variants"]["J"]["checks"]["valid"] for r in records)
        entry = {"processes": count, "backend": records[0]["backend"],
                 "device_kind": records[0]["device_kind"],
                 "joint_alias_floor_ns": quantiles(shams, n=20, method="inclusive")[-1],
                 "reference_passed_in": sum(r["reference_ok"] for r in records),
                 "variants": {}}
        for key in methods(case):
            variant_rows = [r["variants"][key] for r in records]
            valid = sum(row["checks"]["valid"] for row in variant_rows)
            item = {"valid_processes": valid,
                    "planned_temp_bytes": [row["planned_temp_bytes"] for row in variant_rows]}
            if valid == count and valid_joint:
                item.update(
                    latency_ns=median(x[key] for x in per_process),
                    delta_vs_joint_ns=median(x[key] - x["J"] for x in per_process),
                    cost_ratio_vs_joint_1000=median(
                        (v["build_ns"] + 1000 * x[key]) / (r["variants"]["J"]["build_ns"] + 1000 * x["J"])
                        for r, v, x in zip(records, variant_rows, per_process, strict=True)
                    ),
                )
            entry["variants"][key] = item
        results[case] = entry
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--process", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--profile")
    parser.add_argument("--summarize", type=int, metavar="PROCESSES")
    options = parser.parse_args()
    if options.summarize is not None:
        if options.summarize < 1:
            parser.error("Require at least one process")
        summary = summarize(options.out, options.summarize)
        (options.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    else:
        if options.case is None or options.assets is None:
            parser.error("Provide a case and an asset directory")
        if options.profile is not None and options.profile not in methods(options.case):
            parser.error("Select a variant supported by this case")
        if options.process < 0 or options.rounds < 1 or options.warmup < 0:
            parser.error("Invalid process or repetition count")
        run(options)


if __name__ == "__main__":
    main()
