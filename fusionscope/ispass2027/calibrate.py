"""Fit a grain policy on an explicitly listed set of cap-sweep development runs."""
import argparse
from collections import defaultdict
from itertools import product
import json
from math import exp, log
from pathlib import Path
from statistics import mean, median


def read_results(files):
    cells = defaultdict(dict)
    for path in files:
        run = json.loads(path.read_text())
        if run["dump_compiler"] or not run["features"] or not run["affinity"] or run["policy"]:
            raise ValueError(f"Expected a Linux cap sweep without compiler dumps in {path}")
        key = run["case"], tuple(run["affinity"]), run["fixture_sha256"]
        index = run["process_index"]
        if index in cells[key]:
            raise ValueError(f"Duplicate process {index} for {key}")
        cells[key][index] = run
    for key, runs in cells.items():
        if len(runs) < 5:
            raise ValueError(f"Need at least five fresh processes for {key}, got {len(runs)}")
        rows = list(runs.values())
        if any((r["features"], r["target"]) != (rows[0]["features"], rows[0]["target"]) for r in rows):
            raise ValueError(f"Inconsistent compiler features for {key}")
    return cells


def fit(cells, calls, elements, rows):
    def ratio(choose):
        logs = []
        for runs in cells.values():
            per_process = []
            for run in runs.values():
                key = choose(run)
                numerator = run["build_ns"][key] + calls * run["median_ns"][key]
                baseline = run["build_ns"]["J"] + calls * run["median_ns"]["J"]
                per_process.append(numerator / baseline)
            logs.append(log(median(per_process)))
        return exp(mean(logs))

    def request(run, min_elements, min_rows):
        features = run["features"]
        cap = max(1, min(len(run["affinity"]), features["largest_operand_elements"] // min_elements,
                         features["rows"] // min_rows))
        return f"cap-{cap}"

    fixed = {"native": 1.0, "serial": ratio(lambda _: "cap-1"),
             "separate": ratio(lambda _: "S")}
    max_cores = max(len(next(iter(runs.values()))["affinity"]) for runs in cells.values())
    for cap in range(2, max_cores + 1):
        fixed[f"fixed-{cap}"] = ratio(lambda run: f"cap-{min(cap, len(run['affinity']))}")
    candidates = [
        (ratio(lambda run: request(run, elem, row)), elem, row)
        for elem, row in product(elements, rows)
    ]
    value, elem, row = min(candidates)
    return {
        "calls": calls, "development_cells": len(cells), "candidate_count": len(candidates),
        "fixed_ratios": fixed, "policy_ratio": value, "policy": [elem, row],
        "features": ["largest_operand_elements", "observer_output_rows", "allowed_logical_cpus"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--calls", type=int, default=1000)
    args = parser.parse_args()
    cells = read_results(args.runs)
    result = fit(cells, args.calls, (16384, 32768, 65536, 131072, 262144), (16, 32, 64, 128))
    from fusionscope.ispass2027.measure import digest

    result["inputs"] = {str(path): digest(path) for path in args.runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
