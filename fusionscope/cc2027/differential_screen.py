"""Compare native and differential profiling under equal build budgets."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from fusionscope.cc2027.budget_comparison import verified_profile
from fusionscope.cc2027.diagnostic_budget import SCREEN_REQUESTS, summarize


BUDGETS = (2, 3, 5)


def spans(lane, candidates):
    return {
        name: median(row["fusion_span_us"].get(name, 0) for row in lane["requests"])
        for name in candidates
    }


def evaluate_case(root, case, reference):
    candidates = reference["rankings"]["tasks"]
    summary = verified_profile(root / "profile" / case, candidates, ("native", "pass-off"))
    native, serial = (summary["lanes"][name] for name in ("native", "pass-off"))
    native_span, serial_span = (spans(lane, candidates) for lane in (native, serial))
    native_seen, serial_seen = (set(lane["ranked_fusions"]) for lane in (native, serial))
    paired = native_seen & serial_seen
    different = {
        name: serial_span[name] - native_span[name] for name in paired
    }
    priorities = sorted(candidates, key=lambda name: (
        name not in paired, -different.get(name, 0), -native_span[name],
    ))
    changed = {name.replace("-", "_") for name in reference["audit"]["pass-off"]["functions"]}
    screened = [name for name in priorities if name.replace("-", "_") in changed]
    methods = {
        "tasks": candidates,
        "output-bytes": reference["rankings"]["output-bytes"],
        "native-profile": native["ranked_fusions"],
        "differential": priorities,
        "differential-filtered": screened,
    }
    timings = root / "timing" / case
    builds = [json.loads(path.read_text())["build_ns"] for path in sorted(timings.glob("p*/run.json"))]
    if len(builds) != 5:
        raise ValueError(f"Expected five build records for {case}")
    resolved = reference["resolved"]
    best_value = max(resolved.values(), default=None)
    rows = {}
    for method, ordering in methods.items():
        uses_toggle = method.startswith("differential")
        capture = native["capture_and_export_ns"] if method == "native-profile" or uses_toggle else 0
        if uses_toggle:
            capture += serial["capture_and_export_ns"]
        rows[method] = {}
        for budget in BUDGETS:
            tested = ordering[:budget - int(uses_toggle)]
            builds_used = ["pass-off", *tested] if uses_toggle else tested
            value = max((resolved.get(name, 0) for name in tested), default=0)
            rows[method][str(budget)] = {
                "tested": tested,
                "extra_builds": len(builds_used),
                "cost_ns": capture + median(sum(record[name] for name in builds_used) for record in builds),
                "recovered": value / best_value if best_value else None,
                "same_code": sum(not reference["audit"][name]["functions"] for name in tested),
                "unresolved": sum(name not in resolved for name in tested),
            }
    return {
        "eligible": len(candidates),
        "paired_profile_spans": len(paired),
        "passes_filter": len(screened),
        "local_changes": len([name for name in candidates if reference["audit"][name]["functions"]]),
        "code_changes_excluded_by_filter": sorted(
            name for name in candidates if name not in screened and reference["audit"][name]["functions"]
        ),
        "resolved_excluded_by_filter": sorted(set(resolved) - set(screened)),
        "floor_ns": reference["floor_ns"],
        "native_repeat_ns": reference["median_effect_ns"]["native-repeat"],
        "resolved": resolved,
        "strongest_ns": best_value,
        "methods": rows,
    }


def aggregate(entries):
    scores = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        for method, budgets in entry["methods"].items():
            for budget, row in budgets.items():
                scores[method][budget].append(row)
    result = {}
    for method, budgets in scores.items():
        result[method] = {}
        for budget, rows in budgets.items():
            fractions = [row["recovered"] for row in rows if row["recovered"] is not None]
            result[method][budget] = {
                "scoreable": len(fractions),
                "mean_recovered": mean(fractions) if fractions else None,
                "exact_hits": fractions.count(1.0),
                "zero_hits": fractions.count(0.0),
                "median_cost_ms": median(row["cost_ns"] for row in rows) / 1e6,
                "same_code_caps": sum(row["same_code"] for row in rows),
                "unresolved_caps": sum(row["unresolved"] for row in rows),
            }
    return result


def evaluate(root, cases):
    reference = summarize(root, transfer=True, cases=cases)["requests"]
    entries = {case: evaluate_case(root, case, reference[case]) for case in cases}
    return {"requests": entries, "aggregate": aggregate(entries.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.case or SCREEN_REQUESTS), indent=2, allow_nan=False))
