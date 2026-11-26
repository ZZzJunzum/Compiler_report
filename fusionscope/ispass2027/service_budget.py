"""Measure resident-request service and replay periodic observation under a fixed arrival rate."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

from fusionscope.ispass2027.cross_backend import load, validate
from fusionscope.ispass2027.telemetry import fixture, program
import numpy as np

CASES = ("squeezenet11", "bert-attention-s64")
VARIANTS = ("V0", "S", "J", "C")
ROUNDS = 30_000
# Explicit illustrative SLOs for a single resident-request worker.
SCENARIOS = {"cpu": {"squeezenet11": (50, 20), "bert-attention-s64": (250, 4)},
             "gpu": {"squeezenet11": (500, 2), "bert-attention-s64": (1000, 1)}}


def prepare(jax, assets, case):
    if case == "squeezenet11":
        images, references, params, metadata = fixture(assets / "telemetry/fixtures/squeezenet11.npz")
        size = len(metadata["images"])
        indices = [i for i in range(len(images)) if not metadata["images"][i % size]["calibration"]]
        return [(jax.device_put(images[i:i + 1]), params) for i in indices], references[indices, None, :], (
            lambda key: program(case, key)), metadata["fixture_sha256"]

    args, references, make, provenance = load(case, assets, 0)
    return [args], [references], make, provenance["sha256"]


def consume(jax, outputs, widths):
    return [int(x.sum(dtype=np.int64)) / width
            for x, width in zip(jax.device_get(outputs), widths, strict=True)]


def compile_and_validate(jax, case, args, references, make, rng):
    variants = list(VARIANTS)
    rng.shuffle(variants)
    builds, executables = {}, {}
    for key in variants:
        jax.clear_caches()
        start = perf_counter_ns()
        executables[key] = jax.jit(make(key)).lower(*args[0]).compile()
        builds[key] = perf_counter_ns() - start

    diagnostic = jax.jit(make("diagnostic")).lower(*args[0]).compile()
    for inputs, reference in zip(args, references, strict=True):
        main, sites = jax.device_get(diagnostic(*inputs))
        np.testing.assert_allclose(main, reference, rtol=3e-4, atol=3e-4)
        counts = [np.count_nonzero(x > 0, axis=-1).reshape(-1) for x in sites]
        widths = [x.size for x in sites]
        for key, executable in executables.items():
            actual = jax.device_get(executable(*inputs))
            if key == "C":
                totals = [np.asarray(x.sum(dtype=np.int64)) for x in counts]
                if len(actual) != len(totals) + 1:
                    raise ValueError("Malformed compact output")
                for observed, expected in zip(actual[1:], totals, strict=True):
                    if observed.shape != () or observed.dtype != np.int32:
                        raise ValueError("Malformed compact count")
                    np.testing.assert_array_equal(observed, expected)
            else:
                if not validate(actual, main, counts, key)["valid"]:
                    raise ValueError(f"Output validation failed for {case}/{key}")
            np.testing.assert_allclose(actual[0], main, rtol=3e-4, atol=3e-4)
    return executables, builds, widths


def invoke(jax, executable, inputs, widths, key, tracing):
    if tracing:
        import nvtx
        region = lambda name: nvtx.annotate(name, domain="fusionscope")
    else:
        region = lambda _: nullcontext()
    with region("dispatch"):
        outputs = executable(*inputs)
    with region("wait"):
        outputs = jax.block_until_ready(outputs)
    if key != "V0":
        with region("consume"):
            consume(jax, outputs[1:], widths)


def measure(args):
    import jax
    import jaxlib

    jax.config.update("jax_enable_compilation_cache", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    backend = jax.default_backend()
    if backend != args.backend or len(jax.devices()) != 1:
        raise ValueError(f"Unexpected devices: {jax.devices()}")
    rng = random.Random(44381 + args.process)
    inputs, references, make, digest = prepare(jax, args.assets, args.case)
    inputs = jax.block_until_ready(inputs)
    executables, builds, widths = compile_and_validate(jax, args.case, inputs, references, make, rng)
    args.out.mkdir(parents=True)
    order = [rng.randrange(len(inputs)) for _ in range(args.rounds)]
    for _ in range(8):
        for key, executable in executables.items():
            invoke(jax, executable, inputs[0], widths, key, False)
    record = {"case": args.case, "process": args.process, "backend": backend,
              "fixture_sha256": digest, "validated_inputs": len(inputs),
              "jax": jax.__version__, "jaxlib": jaxlib.__version__,
              "device": jax.devices()[0].device_kind, "affinity": sorted(os.sched_getaffinity(0)),
              "build_ns": builds}
    if args.profile:
        import nvtx
        with nvtx.annotate("capture", domain="fusionscope"):
            for i in range(10):
                with nvtx.annotate("request", domain="fusionscope"):
                    invoke(jax, executables[args.profile], inputs[i % len(inputs)], widths, args.profile, True)
        record["profile"] = args.profile
    else:
        times = {key: [] for key in (*VARIANTS, "V0-repeat")}
        dense_indices = []
        for index, row in enumerate(order):
            keys = ["V0", "V0-repeat"]
            if index % 10 == 0:
                keys.extend(VARIANTS[1:])
                dense_indices.append(index)
            rng.shuffle(keys)
            for key in keys:
                variant = "V0" if key == "V0-repeat" else key
                start = perf_counter_ns()
                invoke(jax, executables[variant], inputs[row], widths, variant, False)
                times[key].append(perf_counter_ns() - start)
        record.update(samples_ns=times, request_order=order, monitoring_indices=dense_indices)
    (args.out / "run.json").write_text(json.dumps(record, allow_nan=False) + "\n")


def replay(samples, period):
    finish = 0
    latency = []
    for index, duration in enumerate(samples):
        arrival = index * period
        finish = max(arrival, finish) + duration
        latency.append(finish - arrival)
    return np.asarray(latency)


def summarize_run(run):
    rate, budget_ms = SCENARIOS[run["backend"]][run["case"]]
    period = round(1e9 / rate)
    times = {key: np.asarray(values) for key, values in run["samples_ns"].items()}
    base = times["V0"]
    dense = np.asarray(run["monitoring_indices"])
    if set(times) != set((*VARIANTS, "V0-repeat")) or not np.array_equal(dense, np.arange(0, len(base), 10)):
        raise ValueError("Malformed sampling trace")
    if (len(base) != len(run["request_order"]) or len(times["V0-repeat"]) != len(base)
            or any(len(times[key]) != len(dense) for key in VARIANTS[1:])
            or any(np.min(values) <= 0 for values in times.values())):
        raise ValueError("Malformed service-time trace")
    lanes = {"V0": (base, None), "V0-repeat": (times["V0-repeat"], None)}
    for key in VARIANTS[1:]:
        lanes[f"{key}/100%"] = (times[key], np.arange(len(dense)))
        for interval in (10, 100):
            sampled = dense[::interval // 10]
            service = base.copy()
            service[sampled] = times[key][::interval // 10]
            lanes[f"{key}/{100 // interval}%"] = (service, sampled)

    out = {}
    for lane, (service, sampled) in lanes.items():
        latency = replay(service, period)
        key = lane.split("/")[0]
        build = run["build_ns"]["V0"] if key.startswith("V0") else run["build_ns"][key]
        if sampled is not None and len(sampled) < len(service):
            build += run["build_ns"]["V0"]
        mean = float(np.mean(service))
        out[lane] = {"requests": len(service), "observed_requests": 0 if sampled is None else len(sampled),
                     "build_ns": build, "service_p95_ns": float(np.quantile(service, .95)),
                     "capacity_rps": 1e9 / mean, "response_p95_ns": float(np.quantile(latency, .95)),
                     "response_sampled_p95_ns": None if sampled is None else float(np.quantile(latency[sampled], .95)),
                     "budget_met": bool(np.quantile(latency, .95) <= budget_ms * 1e6),
                     "cost_ns": {str(n): build + n * mean for n in (1000, 10000, 100000)}}
    all_ready = replay(base[dense], period)
    out["V0/100%-matched"] = {"response_p95_ns": float(np.quantile(all_ready, .95)),
                             "service_p95_ns": float(np.quantile(base[dense], .95)),
                             "capacity_rps": 1e9 / float(np.mean(base[dense])),
                             "cost_ns": {str(n): run["build_ns"]["V0"] + n * float(np.mean(base[dense]))
                                         for n in (1000, 10000, 100000)}}
    for lane, row in out.items():
        if "/" not in lane or lane.startswith("V0"):
            continue
        base_key = "V0/100%-matched" if lane.endswith("/100%") else "V0"
        joint = out["J/" + lane.split("/")[1]]
        row["service_p95_over_prediction_pct"] = 100 * (row["service_p95_ns"] / out[base_key]["service_p95_ns"] - 1)
        row["cost_ratio_vs_joint"] = {n: row["cost_ns"][n] / joint["cost_ns"][n] for n in row["cost_ns"]}
    return out


def summarize(root, processes):
    report = {}
    for case in CASES:
        records = [json.loads((root / case / f"p{i}" / "run.json").read_text()) for i in range(processes)]
        sample = records[0]
        if any(record["process"] != i or record["case"] != case or len(record["request_order"]) != ROUNDS
               or any(record[k] != sample[k] for k in ("backend", "device", "affinity", "fixture_sha256"))
               for i, record in enumerate(records)):
            raise ValueError(f"Cohort differs for {case}")
        runs = [summarize_run(record) for record in records]
        rate, budget = SCENARIOS[sample["backend"]][case]
        medians = {}
        for lane, row in runs[0].items():
            medians[lane] = {}
            for name, value in row.items():
                if isinstance(value, bool):
                    medians[lane][name + "_runs"] = sum(run[lane][name] for run in runs)
                elif isinstance(value, dict):
                    medians[lane][name] = {n: median(run[lane][name][n] for run in runs) for n in value}
                elif value is not None:
                    medians[lane][name] = median(run[lane][name] for run in runs)
        report[case] = {"arrival_rps": rate, "budget_ms": budget, "processes": processes,
                        "lanes": medians, "per_process": runs}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--process", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--profile", choices=VARIANTS)
    parser.add_argument("--summarize", type=int)
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.out, args.summarize), indent=2, allow_nan=False))
    else:
        measure(args)


if __name__ == "__main__":
    main()
