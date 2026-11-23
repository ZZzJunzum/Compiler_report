"""Measure exact activation telemetry and a sampled host monitoring path."""
import argparse
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns

from fusionscope.ispass2027.telemetry import MODELS, VARIANTS, fixture, program
import jax
import jaxlib
import numpy as np


ALIASES = ("J1", "J2", "J3")
CADENCES = (1, 10)
CHECKS = (100, 1_000, 10_000)


def fractions(maps, widths):
    return [int(np.sum(value, dtype=np.int64)) / width
            for value, width in zip(maps, widths, strict=True)]


def metrics(times):
    return {"p50_ns": float(np.median(times)), "p95_ns": float(np.quantile(times, .95)),
            "mean_ns": float(np.mean(times))}


def fault_result(values, metadata):
    size = len(metadata["images"])
    clean, low = values[:size], values[size:]
    calibration = np.array([image["calibration"] for image in metadata["images"]])
    center = np.median(clean[calibration], axis=0)
    scores = lambda value: np.mean(np.abs(value - center), axis=1)
    threshold = float(np.quantile(scores(clean[calibration]), .95))
    normal, fault = scores(clean[~calibration]), scores(low[~calibration])
    bigger = np.count_nonzero(fault[:, None] > normal)
    even = np.count_nonzero(fault[:, None] == normal)
    return {"calibration": int(sum(calibration)), "pairs": len(normal), "threshold": threshold,
            "clean_above": int(np.count_nonzero(normal > threshold)),
            "dark_above": int(np.count_nonzero(fault > threshold)),
            "paired_score_increases": int(np.count_nonzero(fault > normal)),
            "score_auc": float((bigger + .5 * even) / (len(normal) * len(fault))),
            "median_paired_score_delta": float(np.median(fault - normal))}


def run(args):
    jax.config.update("jax_enable_compilation_cache", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != args.backend:
        raise ValueError(f"Expected one {args.backend} device, got {devices}")
    args.out.mkdir(parents=True)
    images, reference, params, metadata = fixture(args.assets / f"{args.model}.npz")
    sample_count = 4 if args.smoke else len(images)
    resident = [jax.device_put(images[index:index + 1]) for index in range(sample_count)]
    diagnostic = jax.jit(program(args.model, "diagnostic")).lower(resident[0], params).compile()
    rng = random.Random(24055 + args.process)
    variants = (*VARIANTS, "C") if args.compact else VARIANTS
    order = list(variants)
    rng.shuffle(order)
    executables, builds, buffers = {}, {}, {}
    for variant in order:
        start = perf_counter_ns()
        executable = jax.jit(program(args.model, variant)).lower(resident[0], params).compile()
        builds[variant] = perf_counter_ns() - start
        executables[variant] = executable
        buffers[variant] = executable.memory_analysis().temp_size_in_bytes
        if args.process == 0:
            (args.out / f"{variant}.hlo").write_text(executable.as_text())

    reference_errors, totals, shapes = [], [], None
    checks = {v: {"max_logit_error": 0.0, "bad_logits": 0, "count_mismatches": 0,
                  "images_with_count_mismatch": 0} for v in variants}
    for index, image in enumerate(resident):
        main, sites = jax.device_get(diagnostic(image, params))
        shapes = [site.shape for site in sites]
        denominators = [int(np.prod(shape)) for shape in shapes]
        maps = [np.count_nonzero(site > 0, axis=-1).reshape(-1) for site in sites]
        totals.append(fractions(maps, denominators))
        reference_errors.append(float(np.max(np.abs(main - reference[index]))))
        if not np.allclose(main, reference[index], rtol=3e-4, atol=3e-4):
            raise ValueError(f"Torchvision comparison failed for input {index}: {reference_errors[-1]}")
        for v, executable in executables.items():
            logits, *observed = jax.device_get(executable(image, params))
            row = checks[v]
            row["max_logit_error"] = max(row["max_logit_error"], float(np.max(np.abs(logits - main))))
            row["bad_logits"] += int(not np.allclose(logits, main, rtol=3e-4, atol=3e-4))
            if v == "V0":
                if observed:
                    raise ValueError("Prediction-only variant returned an observation")
                continue
            mismatches = 0
            if v == "C":
                for actual, expected in zip(observed, maps, strict=True):
                    if actual.shape != () or actual.dtype != np.int32:
                        raise ValueError(f"Invalid compact output for input {index}")
                    mismatches += int(actual.item() != int(expected.sum(dtype=np.int64)))
                row["count_mismatches"] += mismatches
                row["images_with_count_mismatch"] += int(mismatches > 0)
                continue
            for actual, expected in zip(observed, maps, strict=True):
                if actual.shape != expected.shape or actual.dtype != np.int32:
                    raise ValueError(f"Output contract mismatch for {v} at input {index}")
                mismatches += int(np.count_nonzero(actual != expected))
            row["count_mismatches"] += mismatches
            row["images_with_count_mismatch"] += int(mismatches > 0)
    record = {"model": args.model, "process": args.process, "host": platform.node(),
              "logical_cpus": sorted(os.sched_getaffinity(0)), "device": devices[0].device_kind,
              "backend": args.backend, "jax": jax.__version__, "jaxlib": jaxlib.__version__,
              "numpy": np.__version__, "fixture_sha256": metadata["fixture_sha256"],
              "checked_requests": sample_count, "site_shapes": shapes, "build_ns": builds,
              "build_order": order, "planned_temp_bytes": buffers, "checks": checks,
              "max_framework_logit_error": max(reference_errors)}
    if args.smoke:
        (args.out / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        return
    record["fault"] = fault_result(np.asarray(totals), metadata)
    record["fractions"] = totals

    size = len(metadata["images"])
    heldout = [i for i in range(len(images)) if not metadata["images"][i % size]["calibration"]]
    request_order = heldout.copy()
    rng.shuffle(request_order)
    additional = rng.sample(heldout, args.requests - len(heldout))
    request_order.extend(additional)
    rng.shuffle(request_order)
    record["request_order"] = request_order

    lanes = {v: (v, 0) for v in variants}
    lanes.update({alias: ("J", 0) for alias in ALIASES})
    lanes.update({f"{v}/{cadence}": (v, cadence) for v in variants[1:] for cadence in CADENCES})
    samples = {key: [] for key in lanes}
    lane_orders = []
    for index in range(-args.warmup, len(request_order)):
        image = resident[request_order[index]]
        same_request_order = list(lanes)
        rng.shuffle(same_request_order)
        for key in same_request_order:
            variant, cadence = lanes[key]
            sampled = bool(cadence and index % cadence == 0)
            executable = executables["V0" if cadence and not sampled else variant]
            start = perf_counter_ns()
            result = jax.block_until_ready(executable(image, params))
            if sampled:
                fractions(jax.device_get(result[1:]), denominators)
            elapsed = perf_counter_ns() - start
            if index >= 0:
                samples[key].append(elapsed)
        if index >= 0:
            lane_orders.append(same_request_order)
    record.update(samples_ns=samples, lane_orders=lane_orders, warmups=args.warmup)
    (args.out / "run.json").write_text(json.dumps(record, allow_nan=False) + "\n")


def summarize(root, processes):
    out = {}
    for model in MODELS:
        runs = [json.loads((root / model / f"p{index}" / "run.json").read_text())
                for index in range(processes)]
        if any(r["model"] != model or r["process"] != index or r["checked_requests"] != 160
               or r["fixture_sha256"] != runs[0]["fixture_sha256"]
               or r["backend"] != runs[0]["backend"] or r["device"] != runs[0]["device"]
               for index, r in enumerate(runs)):
            raise ValueError(f"Inconsistent cohort for {model}")
        keys = runs[0]["samples_ns"]
        per_run = [{key: metrics(samples) for key, samples in r["samples_ns"].items()} for r in runs]
        floor = {field: float(np.quantile([abs(median(r[a][field] - r["J"][field] for r in per_run))
                                          for a in ALIASES], .95)) for field in ("p50_ns", "p95_ns")}
        entry = {"backend": runs[0]["backend"], "device": runs[0]["device"], "runs": len(runs),
                 "fixture_sha256": runs[0]["fixture_sha256"], "site_shapes": runs[0]["site_shapes"],
                 "alias_floor_ns": floor, "fault": runs[0]["fault"], "lanes": {}}
        for key in keys:
            if key in ALIASES:
                continue
            variant = key.split("/")[0]
            valid = all(not r["checks"][variant]["count_mismatches"]
                        and not r["checks"][variant]["bad_logits"] for r in runs)
            aggregate = {"valid": valid, "count_mismatches": [r["checks"][variant]["count_mismatches"]
                                                              for r in runs]}
            if valid:
                aggregate.update({field: median(m[key][field] for m in per_run)
                                  for field in ("p50_ns", "p95_ns", "mean_ns")})
                aggregate.update({f"{field}_over_v0_pct":
                                  100 * median(m[key][field] / m["V0"][field] - 1 for m in per_run)
                                  for field in ("p50_ns", "p95_ns", "mean_ns")})
                if "/" in key:
                    cadence = int(key.split("/")[1])
                    aggregate["sampled_request_p95_ns"] = float(median(
                        np.quantile(r["samples_ns"][key][::cadence], .95) for r in runs))
                aggregate["build_ns"] = median(r["build_ns"][variant] +
                                               (r["build_ns"]["V0"] if key.endswith("/10") else 0)
                                               for r in runs)
                aggregate["total_cost_ns"] = {str(n): median(
                    r["build_ns"][variant] + (r["build_ns"]["V0"] if key.endswith("/10") else 0)
                    + n * m[key]["mean_ns"] for r, m in zip(runs, per_run, strict=True)) for n in CHECKS}
                if variant != "V0":
                    joint = "J" + key[len(variant):]
                    aggregate["total_cost_ratio_vs_joint"] = {str(n): median(
                        ((r["build_ns"][variant] + (r["build_ns"]["V0"] if key.endswith("/10") else 0)
                          + n * m[key]["mean_ns"]) /
                         (r["build_ns"]["J"] + (r["build_ns"]["V0"] if key.endswith("/10") else 0)
                          + n * m[joint]["mean_ns"])) for r, m in zip(runs, per_run, strict=True))
                        for n in CHECKS} if all(not r["checks"]["J"]["count_mismatches"]
                                               and not r["checks"]["J"]["bad_logits"] for r in runs) else {}
            aggregate["planned_temp_bytes"] = [r["planned_temp_bytes"][variant] for r in runs]
            entry["lanes"][key] = aggregate
        out[model] = entry
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--process", type=int, default=0)
    parser.add_argument("--requests", type=int, default=160)
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--summarize", type=int)
    args = parser.parse_args()
    if args.summarize:
        (args.out / "summary.json").write_text(json.dumps(summarize(args.out, args.summarize), indent=2) + "\n")
    else:
        if not args.model or not args.assets or not 120 <= args.requests <= 240 or not 1 <= args.warmup <= 120:
            parser.error("A model, fixture directory, 120–240 requests and 1–120 warmups are required")
        run(args)


if __name__ == "__main__":
    main()
