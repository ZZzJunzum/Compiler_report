"""Check selector coverage and comparison budgets on complete model requests."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from collections import Counter
from itertools import combinations
from statistics import median
from time import perf_counter_ns

from fusionscope.cc2027.npbench_adapter import CASES as SMALL_PUBLIC_CASES, LARGE_CASES, EXTENDED_CASES, DYNAMIC_CASES
from fusionscope.cc2027.efficientnet_request import CASE as EFFICIENTNET_CASE
from fusionscope.cc2027.partition_probe import (
    ALIASES, compile_mode, model_request, partition_count, reduction_candidates, structure,
)
from fusionscope.cc2027.vision_requests import MODELS as VISION_REQUESTS
from fusionscope.hlo import Module
from fusionscope.ispass2027.compiler_audit import artifact_sets, changes, functions, signatures


PUBLIC_CASES = (*SMALL_PUBLIC_CASES, *LARGE_CASES, *EXTENDED_CASES, *DYNAMIC_CASES)
REQUESTS = ("bert-attention-s128", "resnet18-b1", "squeezenet11", "mobilenetv2")
TRANSFER_REQUESTS = ("bert-ffn-s64", "bert-attention-s64", "squeezenet11-b4", "mobilenetv2-b4")
SCREEN_REQUESTS = ("bert-ffn-s128", "squeezenet11-b2", "mobilenetv2-logits", "regnetx-400mf-logits")
REPLICATION_REQUESTS = ("squeezenet11-logits", "shufflenetv2-x05-logits", EFFICIENTNET_CASE)
CONTROLS = ("one", "squares", "shared", "two", "pointwise", "main-only")
PROCESSES, WARMUP, ROUNDS = 5, 10, 36


def save(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def request(case, assets):
    if case in PUBLIC_CASES:
        from fusionscope.cc2027.npbench_adapter import request as public_request

        return public_request(case, assets)
    if case == EFFICIENTNET_CASE:
        from fusionscope.cc2027.efficientnet_request import request as efficientnet

        return efficientnet(assets)
    if case.removesuffix("-logits") in VISION_REQUESTS:
        from fusionscope.cc2027.vision_requests import request as vision_request

        provenance, inputs, function, reference = vision_request(case.removesuffix("-logits"), assets)
        if case.endswith("-logits"):
            def logits_only(*args):
                return function(*args)[:1]

            return provenance, inputs, logits_only, reference[:1]
        return provenance, inputs, function, reference
    if case.startswith(("bert-", "resnet")):
        return model_request(case, assets)
    import jax
    import numpy as np
    from fusionscope.ispass2027.telemetry import fixture, program

    model = case.removesuffix("-b4").removesuffix("-b2").removesuffix("-logits")
    indices = {"squeezenet11-b2": slice(5, 7), "mobilenetv2-logits": slice(5, 6)}.get(
        case, slice(1, 5) if case.endswith("-b4") else slice(0, 1),
    )
    path = assets / "telemetry" / f"{model}.npz"
    images, reference, params, metadata = fixture(path)
    inputs = (jax.device_put(images[indices]), params)
    if case.endswith("-logits"):
        provenance = {"file": path.name, "sha256": metadata["fixture_sha256"]}
        return provenance, inputs, program(model, "V0"), (reference[indices],)
    main, sites = jax.device_get(jax.jit(program(model, "diagnostic"))(*inputs))
    np.testing.assert_allclose(main, reference[indices], atol=3e-4, rtol=3e-4)
    counts = [np.count_nonzero(site > 0, axis=-1).reshape(-1) for site in sites]
    return {"file": path.name, "sha256": metadata["fixture_sha256"]}, inputs, program(model, "J"), (main, *counts)


def covering_program(mode):
    import jax.numpy as jnp

    def forward(x, y):
        reduced = jnp.max(jnp.abs(x * 1.125 + 0.25), axis=-1)
        if mode == "shared":
            return jnp.square(reduced), reduced
        main = jnp.maximum(y * 1.125 + 0.125, 0)
        if mode == "main-only":
            return main
        if mode == "pointwise":
            return main, x + 1
        if mode == "two":
            return main, reduced, jnp.sum(y * y, axis=-1)
        if mode == "squares":
            return main, jnp.sum(x * x, axis=-1)
        return main, reduced

    return forward


def coverage(assets, out):
    import jax
    import numpy as np

    out.mkdir(parents=True)
    jax.config.update("jax_enable_compilation_cache", False)
    cases = {case: request(case, assets)[1:3] for case in REQUESTS}
    rng = np.random.default_rng(23717)
    for size, rows in (("medium", 128), ("large", 1536)):
        x, y = jax.device_put(tuple(rng.normal(size=(rows, width)).astype(np.float32) for width in (384, 640)))
        for mode in CONTROLS:
            cases[f"{mode}-{size}"] = ((x, y), covering_program(mode))
    for case, (inputs, function) in cases.items():
        executable, _, _ = compile_mode(jax, function, inputs, "native")
        (out / f"{case}.hlo").write_text(executable.as_text())
    save(out / "coverage.json", coverage_report(out))


def coverage_report(out):
    names = [*REQUESTS, *(f"{mode}-{size}" for size in ("medium", "large") for mode in CONTROLS)]
    return {name: reduction_candidates((out / f"{name}.hlo").read_text()) for name in names}


def output_bytes(shape):
    match = re.fullmatch(r"(pred|[a-z]+\d+)\[([\d,]*)\](?:\{[^}]*\})?", shape)
    if match is None:
        return 0
    dtype, dims = match.groups()
    width = 1 if dtype == "pred" else (int(re.search(r"\d+", dtype)[0]) + 7) // 8
    return width * math.prod(int(d) for d in dims.split(",") if d)


def rankings(hlo):
    candidates = reduction_candidates(hlo)
    kernels = structure(hlo)
    module = Module(hlo)
    ops = {op.name: op for op in module.comps[module.entry]}
    eligible = [name for name, row in kernels.items()
                if row["kind"] == "fusion" and partition_count(row) > 1]
    return {
        "target": candidates if len(candidates) == 1 and candidates[0] in eligible else [],
        "tasks": sorted(eligible, key=lambda name: -partition_count(kernels[name])),
        "output-bytes": sorted(eligible, key=lambda name: -output_bytes(ops[name].shape)),
    }


def audit(out, lanes):
    baseline = artifact_sets(out / "compiler" / "native")
    opt, hashes = functions(baseline, module_scoped=True), signatures(baseline)
    result = {}
    for lane in lanes:
        if lane == "native":
            continue
        files = artifact_sets(out / "compiler" / lane)
        lane_opt = functions(files, module_scoped=True)
        name_counts = Counter(symbol for _, symbol in opt.keys() | lane_opt.keys())
        changed_functions = sorted(
            symbol if name_counts[symbol] == 1 else f"{module}/{symbol}"
            for module, symbol in changes(opt, lane_opt)
        )
        delta = changes(hashes, signatures(files))
        changed_objects = sorted(name for name in delta if name.endswith(".o"))
        if lane == "native-repeat":
            expected = []
        elif lane == "pass-off":
            expected = None
        else:
            expected = [lane.replace("-", "_")]
        actual_names = {name.replace("-", "_") for name in changed_functions}
        if expected is not None and (actual_names - set(expected)
                                     or len(changed_objects) != len(changed_functions)):
            raise ValueError(f"Unexpected code differences for {lane}")
        result[lane] = {"functions": changed_functions, "objects": changed_objects,
                        "buffer_reports": sorted(name for name in delta if not name.endswith((".o", ".ll")))}
    return result


def run(case, assets, out, process, capture, candidates=None, *, scoped_only=False):
    import jax
    import numpy as np

    if jax.default_backend() != "cpu" or len(os.sched_getaffinity(0)) != 4:
        raise ValueError("Use a CPU process pinned to four physical cores")
    jax.config.update("jax_enable_compilation_cache", False)
    provenance, inputs, function, reference = request(case, assets)
    native, _, stable = compile_mode(jax, function, inputs, "native")
    hlo = native.as_text()
    ranked = rankings(hlo)
    native_kernels = structure(hlo)
    targets = measured_candidates(ranked, candidates)
    if not targets:
        raise ValueError(f"No partitioned fusions in {case}")
    out.mkdir(parents=True)
    configs = {"native": "native", "native-repeat": "native"}
    if not scoped_only:
        configs["pass-off"] = "pass-off"
    configs.update(dict.fromkeys(targets, "target-off"))
    rng = random.Random(75401 + process)
    order = list(configs)
    rng.shuffle(order)
    executables, build, checks = {}, {}, {}
    for lane in order:
        mode = configs[lane]
        capture_dir = out / "compiler" / lane if capture else None
        executable, build[lane], source = compile_mode(jax, function, inputs, mode, lane, capture_dir)
        actual_hlo = executable.as_text()
        (out / f"{lane}.hlo").write_text(actual_hlo)
        actual = structure(actual_hlo)
        if source != stable:
            raise ValueError(f"StableHLO changed for {lane}")
        if mode == "pass-off":
            if any(partition_count(row) != 1 for row in actual.values()):
                raise ValueError("Pass-off retained partitions")
        else:
            expected = {n: {**row, "partitions": []} if mode == "target-off" and n == lane else row
                        for n, row in native_kernels.items()}
            if actual != expected:
                raise ValueError(f"Unexpected HLO scope for {lane}")
        errors = []
        outputs = jax.device_get(executable(*inputs))
        if provenance.get('reference_output_indices') is not None:
            outputs = tuple(outputs[i] for i in provenance['reference_output_indices'])
        for index, (got, want) in enumerate(zip(outputs, reference, strict=True)):
            dtype = want.dtype if case in PUBLIC_CASES else (np.float32 if index == 0 else np.int32)
            if got.dtype != dtype or got.shape != want.shape:
                raise ValueError(f"Output type or shape differs for {lane}/{index}")
            floating_output = (np.issubdtype(want.dtype, np.inexact)
                               if case in PUBLIC_CASES else index == 0)
            if floating_output:
                np.testing.assert_allclose(got, want, atol=3e-4, rtol=3e-4)
            else:
                np.testing.assert_array_equal(got, want)
            errors.append(float(np.max(np.abs(got - want))))
        checks[lane] = errors
        executables[lane] = executable
    (out / "input.mlir").write_text(stable)
    record = {**provenance, "process": process, "case": case, "build_ns": build,
              "validation_max_abs_error": checks, "stablehlo_sha256": hashlib.sha256(stable.encode()).hexdigest(),
              "affinity": sorted(os.sched_getaffinity(0)), "ranking": ranked}
    if candidates is not None:
        record["measured_candidates"] = targets
    if scoped_only:
        record["scoped_only"] = True
    if capture:
        record["audit"] = audit(out, configs)
    else:
        lanes = {**executables, **{alias: executables["native"] for alias in ALIASES}}
        samples = {key: [] for key in lanes}
        for repeat in range(-WARMUP, ROUNDS):
            order = list(lanes)
            rng.shuffle(order)
            for lane in order:
                start = perf_counter_ns()
                jax.block_until_ready(lanes[lane](*inputs))
                elapsed = perf_counter_ns() - start
                if repeat >= 0:
                    samples[lane].append(elapsed)
        record["timings_ns"] = samples
    save(out / "run.json", record)


def measured_candidates(rankings, candidates):
    if candidates is None:
        return rankings["tasks"]
    if len(set(candidates)) != len(candidates) or not set(candidates) <= set(rankings["tasks"]):
        raise ValueError("The follow-up must specify distinct natively partitioned fusions")
    return list(candidates)


def summarize(root, transfer=False, cases=None):
    coverage = {}
    if not transfer:
        coverage = coverage_report(root / "coverage")
        if coverage != json.loads((root / "coverage/coverage.json").read_text()):
            raise ValueError("Coverage differs from archived HLO")
        if any(v for k, v in coverage.items() if k.startswith(("shared-", "pointwise-", "main-only-"))):
            raise ValueError("A negative control produced an eligible candidate")
    output = {"coverage": coverage, "requests": {}}
    for case in cases or (TRANSFER_REQUESTS if transfer else REQUESTS):
        capture = root / "audit" / case
        recorded = json.loads((capture / "run.json").read_text())
        ranked = rankings((capture / "native.hlo").read_text())
        targets = measured_candidates(ranked, recorded.get("measured_candidates"))
        labels = ["native", "native-repeat"]
        if not recorded.get("scoped_only"):
            labels.append("pass-off")
        labels.extend(targets)
        code = audit(capture, labels)
        if recorded["audit"] != code or recorded["ranking"] != ranked:
            raise ValueError(f"Audit differs for {case}")
        rows, builds = [], []
        for i in range(PROCESSES):
            folder = root / "timing" / case / f"p{i}"
            record = json.loads((folder / "run.json").read_text())
            samples = record["timings_ns"]
            digest = hashlib.sha256((folder / "input.mlir").read_bytes()).hexdigest()
            if (record["case"] != case or record["process"] != i or record["ranking"] != ranked
                    or record.get("measured_candidates") != recorded.get("measured_candidates")
                    or record.get("scoped_only") != recorded.get("scoped_only")
                    or record["sha256"] != recorded["sha256"] or record["affinity"] != recorded["affinity"]
                    or record.get("source_count_mismatched_locations")
                    != recorded.get("source_count_mismatched_locations")
                    or record["stablehlo_sha256"] != digest or set(record["validation_max_abs_error"]) != set(labels)
                    or rankings((folder / "native.hlo").read_text()) != ranked or set(samples) != set((*labels, *ALIASES))
                    or any(len(vals) != ROUNDS for vals in samples.values())):
                raise ValueError(f"Inconsistent timing cohort for {case}/{i}")
            rows.append({k: median(v) for k, v in samples.items()})
            builds.append(record["build_ns"])
        floor = max(abs(median(row[a] - row[b] for row in rows))
                    for a, b in combinations(("native", *ALIASES), 2))
        effects = {name: [r[name] - r["native"] for r in rows] for name in labels[1:]}
        resolved = {name: median(effects[name]) for name in targets
                    if code[name]["functions"] and median(effects[name]) > floor
                    and sum(t > 0 for t in effects[name]) >= 4}
        output["requests"][case] = row = {
            "rankings": ranked, "effects_ns": effects,
            "median_effect_ns": {key: median(vals) for key, vals in effects.items()},
            "floor_ns": floor, "audit": code,
        }
        if "measured_candidates" in recorded:
            row["resolved"] = resolved
            row["measured_candidates"] = targets
            continue
        best = max(resolved.values(), default=0)
        budgets = {}
        for method, order in ranked.items():
            budgets[method] = {}
            for limit in (1, 3):
                prefix = order[:limit]
                found = max((resolved.get(n, 0) for n in prefix), default=0)
                budgets[method][str(limit)] = {
                    "tested": prefix,
                    "build_ns": median(sum(build[n] for n in prefix) for build in builds),
                    "fraction_of_best": found / best if best else None,
                }
        row["budgets"] = budgets
        row["resolved"] = resolved
        row["sweep_build_ns"] = median(sum(build[n] for n in targets) for build in builds)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--case", choices=(*REQUESTS, *TRANSFER_REQUESTS, *VISION_REQUESTS, *SCREEN_REQUESTS, *REPLICATION_REQUESTS, *PUBLIC_CASES))
    parser.add_argument("--process", type=int, choices=range(PROCESSES), default=0)
    capture_mode = parser.add_mutually_exclusive_group()
    capture_mode.add_argument("--audit", action="store_true")
    capture_mode.add_argument("--audit-timing", action="store_true",
                              help="New cohort: bind artifact audits to the actual timed executables")
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--only", action="append", choices=(*REQUESTS, *TRANSFER_REQUESTS, *VISION_REQUESTS, *SCREEN_REQUESTS, *REPLICATION_REQUESTS, *PUBLIC_CASES))
    parser.add_argument("--candidate", action="append", help="Measure only these fusions in a follow-up")
    parser.add_argument("--scoped-only", action="store_true", help="Skip whole-pass controls in a scoped verification")
    args = parser.parse_args()
    if args.audit_timing and (not args.case or args.coverage or args.only):
        parser.error("--audit-timing requires one --case")
    if args.scoped_only and not args.candidate:
        parser.error("--scoped-only requires a candidate prefix")
    if args.candidate and not args.case:
        parser.error("--candidate requires --case")
    if args.only and (not args.transfer or args.case or args.coverage):
        parser.error("--only selects complete transfer cases for offline replay")
    if args.coverage:
        coverage(args.assets, args.out)
    elif args.case:
        if args.audit_timing:
            from fusionscope.cc2027.linked_timing import run as linked_run

            linked_run(args.case, args.assets, args.out, args.process, candidates=args.candidate,
                       scoped_only=args.scoped_only, warmup=WARMUP, rounds=ROUNDS, all_candidates=True)
        else:
            run(args.case, args.assets, args.out, args.process, args.audit, args.candidate, scoped_only=args.scoped_only)
    else:
        print(json.dumps(summarize(args.out, transfer=args.transfer, cases=args.only), indent=2, allow_nan=False))
