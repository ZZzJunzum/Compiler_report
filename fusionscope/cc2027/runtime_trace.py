"""Rank native fusions by sampled request span time and inspect scoped dispatch."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from fusionscope.cc2027.diagnostic_budget import (
    PUBLIC_CASES, REPLICATION_REQUESTS, REQUESTS, SCREEN_REQUESTS, TRANSFER_REQUESTS, VISION_REQUESTS, rankings, request,
)
from fusionscope.cc2027.partition_probe import compile_mode, reduction_candidates, test_inputs, program


def analyze(path, candidates, calls):
    with gzip.open(path, "rt") as stream:
        events = sorted((e for e in json.load(stream)["traceEvents"] if e.get("ph") == "X"), key=lambda e: e["ts"])
    windows = sorted((e["ts"], e["ts"] + e["dur"]) for e in events if e["name"] == "cc_request")
    if len(windows) != calls:
        raise ValueError(f"Expected {calls} profiled requests, found {len(windows)}")
    names = set(candidates)
    requests = []
    for start, end in windows:
        totals = Counter()
        dispatch = Counter()
        execution = []
        for event in events:
            if not start <= event["ts"] < end:
                continue
            label = event["name"]
            op = event.get("args", {}).get("hlo_op")
            if op is not None:
                execution.append(op)
                if op in names:
                    totals[op] += event["dur"]
            if any(token in label.lower() for token in ("parallel", "threadpool", "thunk", "copy", "dispatch")):
                dispatch[label] += 1
        requests.append({"fusion_span_us": dict(totals), "dispatch_and_copy_events": dict(dispatch),
                         "observed_hlo_order": execution})
    ranked = sorted(candidates, key=lambda name: -median(row["fusion_span_us"].get(name, 0)
                                                         for row in requests))
    covered = [name for name in ranked if any(name in row["fusion_span_us"] for row in requests)]
    return {"ranked_fusions": covered, "candidate_count": len(candidates), "requests": requests}


def run(case, assets, out, calls, *, global_only=False, native_only=False):
    import jax

    jax.config.update("jax_enable_compilation_cache", False)
    if jax.default_backend() != "cpu":
        raise ValueError("The trace measures XLA CPU")
    if case.startswith("maxabs-"):
        _, values, _ = test_inputs(case, 0)
        inputs, make = jax.device_put(values), program("maxabs")
    else:
        _, inputs, make, _ = request(case, assets)
    native, _, _ = compile_mode(jax, make, inputs, "native")
    hlo = native.as_text()
    candidates = rankings(hlo)["tasks"]
    eligible = reduction_candidates(hlo)
    lanes = {"native": native}
    if len(eligible) == 1 and not global_only and not native_only:
        lanes["target-off"] = compile_mode(jax, make, inputs, "target-off", eligible[0])[0]
    if not native_only:
        lanes["pass-off"] = compile_mode(jax, make, inputs, "pass-off")[0]
    result = {"case": case, "candidates": candidates, "selected": eligible, "lanes": {}}
    for key, executable in lanes.items():
        folder = out / key
        for _ in range(8):
            jax.block_until_ready(executable(*inputs))
        start = perf_counter_ns()
        with jax.profiler.trace(str(folder), create_perfetto_trace=True):
            for _ in range(calls):
                with jax.profiler.TraceAnnotation("cc_request"):
                    jax.block_until_ready(executable(*inputs))
        cost = perf_counter_ns() - start
        trace, = folder.rglob("perfetto_trace.json.gz")
        analyzed = analyze(trace, candidates, calls)
        result["lanes"][key] = {"capture_and_export_ns": cost, **analyzed}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=(*REQUESTS, *TRANSFER_REQUESTS, *VISION_REQUESTS, *SCREEN_REQUESTS, *REPLICATION_REQUESTS, *PUBLIC_CASES, "maxabs-large-heavy", "bert-attention-s16"), required=True)
    parser.add_argument("--calls", type=int, default=20)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--global-only", action="store_true")
    modes.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    run(args.case, args.assets, args.out, args.calls, global_only=args.global_only, native_only=args.native_only)
