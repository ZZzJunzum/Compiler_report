"""Check the replay's budget decisions with paced resident-request execution."""
import argparse
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns, sleep

import jax
import numpy as np

from fusionscope.ispass2027.service_budget import CASES, SCENARIOS, compile_and_validate, invoke, prepare

CALLS = 1000
PERIODS = {"V0": None, "J/1": 100, "J/10": 10, "J/100": 1}


def run(args):
    jax.config.update("jax_enable_compilation_cache", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    if jax.default_backend() != "cpu":
        raise ValueError("Expected an allocated CPU")
    rate, budget = SCENARIOS["cpu"][args.case]
    period = round(1e9 / rate)
    rng = random.Random(74913 + args.process)
    inputs, reference, make, digest = prepare(jax, args.assets, args.case)
    executables, _, widths = compile_and_validate(jax, args.case, inputs, reference, make, rng)
    rows = [rng.randrange(len(inputs)) for _ in range(CALLS)]
    order = list(PERIODS)
    rng.shuffle(order)
    times = {}
    for lane in order:
        cadence = PERIODS[lane]
        warm = "V0" if cadence is None else "J"
        for index in rows[:8]:
            invoke(jax, executables[warm], inputs[index], widths, warm, False)
        first = perf_counter_ns()
        samples = []
        for index, row in enumerate(rows):
            arrival = first + period * index
            remaining = arrival - perf_counter_ns()
            if remaining > 0:
                sleep(remaining / 1e9)
            start = perf_counter_ns()
            key = "J" if cadence is not None and index % cadence == 0 else "V0"
            invoke(jax, executables[key], inputs[row], widths, key, False)
            finish = perf_counter_ns()
            samples.append((start - arrival, finish - start))
        times[lane] = samples
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record = {"case": args.case, "process": args.process, "rate_rps": rate,
              "budget_ms": budget, "jax": jax.__version__, "fixture_sha256": digest,
              "samples": times, "request_order": rows, "lane_order": order}
    with args.out.open("x") as stream:
        json.dump(record, stream, allow_nan=False)


def summarize(root):
    report = {}
    for case in CASES:
        runs = [json.loads((root / f"{case}-{i}.json").read_text()) for i in range(3)]
        rate, budget = SCENARIOS["cpu"][case]
        data = {}
        for key in PERIODS:
            tails, mean_delays, completed_rates = [], [], []
            for i, record in enumerate(runs):
                if (i != record["process"] or case != record["case"] or rate != record["rate_rps"]
                        or budget != record["budget_ms"] or record["fixture_sha256"] != runs[0]["fixture_sha256"]):
                    raise ValueError("Invalid paced cohort")
                samples = np.asarray(record["samples"][key])
                if samples.shape != (CALLS, 2) or (samples < 0).any():
                    raise ValueError("Unexpected timing dimensions")
                completion = samples.sum(axis=1)
                tails.append(float(np.quantile(completion, .95)))
                mean_delays.append(float(np.mean(samples[:, 0])))
                completed_rates.append(CALLS * 1e9 / ((CALLS - 1) * round(1e9 / rate) + completion[-1]))
            data[key] = {"response_p95_ns": median(tails), "per_process_response_p95_ns": tails,
                         "mean_start_delay_ns": median(mean_delays),
                         "budget_met_runs": sum(x <= budget * 1e6 for x in tails),
                         "completed_rps": median(completed_rates)}
        report[case] = {"budget_ms": budget, "rate_rps": rate, "lanes": data}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--process", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.out), indent=2, allow_nan=False))
    else:
        run(args)
