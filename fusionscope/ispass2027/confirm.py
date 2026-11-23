"""Summarize a fixed policy against contemporaneous fixed comparator runs."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from math import exp, log
from pathlib import Path
from statistics import mean, median, quantiles


def load(paths, expected, process_count=5):
    groups = defaultdict(dict)
    for path in paths:
        run = json.loads(path.read_text())
        if run.get("dump_compiler") or tuple(run["policy"] or ()) != expected:
            raise ValueError(f"Wrong timing or policy settings in {path}")
        key = run["case"], tuple(run["affinity"]), run["fixture_sha256"]
        index = run["process_index"]
        if index in groups[key]:
            raise ValueError(f"Duplicate process {index} for {key}")
        groups[key][index] = run
    if not groups or any(set(processes) != set(range(process_count)) for processes in groups.values()):
        raise ValueError(f"Expected runs from exactly {process_count} fresh processes in every cell")
    return {key: list(group.values()) for key, group in groups.items()}


def cell_time(run, method, calls):
    return run["build_ns"][method] + calls * run["median_ns"][method]


def ratio(groups, policy, comparator, calls):
    local = []
    for processes in groups.values():
        values = []
        for run in processes:
            a = cell_time(run, policy(run), calls)
            b = cell_time(run, comparator(run), calls)
            values.append(a / b)
        local.append(median(values))
    return exp(mean(map(log, local)))


def report(groups):
    def method(key):
        return lambda _: key

    choices = {"native": method("J"), "independent": method("S"), "serial": method("cap-1")}
    max_cores = max(len(affinity) for _, affinity, _ in groups)
    for cap in range(2, max_cores + 1):
        choices[f"fixed-{cap}"] = lambda run, bound=cap: f"cap-{min(bound, len(run['affinity']))}"
    budgets = {}
    for calls in (1, 100, 1000, 10000):
        fixed = {name: ratio(groups, pick, method("J"), calls) for name, pick in choices.items()}
        name = min(fixed, key=fixed.get)
        budgets[str(calls)] = {
            "fixed_relative_to_native": fixed, "best_comparator": name,
            "policy_relative_to_native": ratio(groups, method("policy"), method("J"), calls),
            "policy_relative_to_best": ratio(groups, method("policy"), choices[name], calls),
        }
    per_cell = []
    for (case, affinity, digest), runs in sorted(groups.items()):
        sham_keys = ("J", "J-aa1", "J-aa2", "J-aa3")
        shams = [abs(median(run["median_ns"][a] - run["median_ns"][b] for run in runs))
                 for a, b in combinations(sham_keys, 2)]
        floor = quantiles(shams, n=20, method="inclusive")[-1]
        delta = median(run["median_ns"]["policy"] - run["median_ns"]["J"] for run in runs)
        per_cell.append({
            "case": case, "affinity": affinity, "fixture_sha256": digest,
            "policy_minus_native_ns": delta, "repeatability_floor_ns": floor,
            "full_affinity_regression": len(affinity) == max_cores and delta > floor,
            "partition_changed": any(
                run["partition_structure"]["J"] != run["partition_structure"]["policy"] for run in runs
            ),
        })
    verdict = budgets["1000"]["policy_relative_to_best"] <= 0.95 and not any(
        row["full_affinity_regression"] for row in per_cell
    )
    return {"cells": per_cell, "budgets": budgets, "meets_performance_gate": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--processes", type=int, default=5)
    args = parser.parse_args()
    policy = tuple(json.loads(args.lock.read_text())["policy"])
    groups = load(args.runs, policy, args.processes)
    result = report(groups)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
