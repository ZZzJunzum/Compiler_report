"""Descriptive reanalysis of the frozen panel; no new independent timing runs."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median

from fusionscope.cc2027.diagnostic_budget import summarize
from fusionscope.cc2027.partition_probe import ALIASES

METHODS = ("native-profile", "differential")


def evaluate(resolved, selected):
    best = max(resolved.values(), default=None)
    return None if best is None else max((resolved.get(name, 0) for name in selected), default=0) / best


def report(root, stored):
    cohorts, totals = {}, {key: [] for key in ("positive_3_of_5", "positive_4_of_5", "positive_5_of_5", "omit_one")}
    for host, cases in stored["requests"].items():
        refs = summarize(root / host, transfer=True, cases=list(cases))["requests"]
        for case, scores in cases.items():
            ref = refs[case]
            timings = [json.loads((root / host / "timing" / case / f"p{i}/run.json").read_text())["timings_ns"]
                       for i in range(5)]
            baselines = [{k: median(row[k]) for k in ("native", *ALIASES)} for row in timings]
            variants = [(f"positive_{threshold}_of_5", list(range(5)), threshold) for threshold in (3, 4, 5)]
            variants += [("omit_one", [i for i in range(5) if i != omitted], 3) for omitted in range(5)]
            rows = []
            for label, retained, threshold in variants:
                floor = max(abs(median(baselines[i][a] - baselines[i][b] for i in retained))
                            for a, b in combinations(("native", *ALIASES), 2))
                resolved = {}
                for name in ref["rankings"]["tasks"]:
                    effects = [ref["effects_ns"][name][i] for i in retained]
                    if ref["audit"][name]["functions"] and median(effects) > floor and sum(v > 0 for v in effects) >= threshold:
                        resolved[name] = median(effects)
                result = {m: evaluate(resolved, scores["methods"][m]["3"]["tested"]) for m in METHODS}
                result.update(label=label, retained=retained, floor_ns=floor,
                              winner=max(resolved, key=resolved.get, default=None))
                if label == "positive_4_of_5":
                    for method in METHODS:
                        if result[method] != scores["methods"][method]["3"]["recovered"]:
                            raise ValueError(f"Primary recovery changed for {host}/{case}/{method}")
                rows.append(result)
                totals[label].append(result)
            cohorts[f"{host}/{case}"] = rows
    summary = {}
    for label, rows in totals.items():
        summary[label] = {"comparisons": len(rows), "scoreable": sum(row[METHODS[0]] is not None for row in rows)}
        for method in METHODS:
            values = [row[method] for row in rows if row[method] is not None]
            summary[label][method] = {"mean_recovery": mean(values) if values else None,
                                      "exact_hits": sum(v == 1 for v in values)}
    return {"cohorts": cohorts, "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--scores", type=Path, default=Path("results/cc2027/partition/screen-fresh.json"))
    args = parser.parse_args()
    print(json.dumps(report(args.root, json.loads(args.scores.read_text())), indent=2, allow_nan=False))
