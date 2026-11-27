"""Compare native and differential profiling under equal build budgets."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from fusionscope.cc2027.budget_comparison import verified_profile
from fusionscope.cc2027.diagnostic_budget import SCREEN_REQUESTS, TRANSFER_REQUESTS, summarize


BUDGETS = (2, 3, 5)
HOSTS = ("amd", "intel")
CONFIRM_CASES = ("bert-ffn-s128", "mobilenetv2-logits")
RETROSPECTIVE = {
    "transfer": TRANSFER_REQUESTS,
    "shufflenet": ("shufflenetv2-x05",),
    "regnet": ("regnetx-400mf",),
}


def spans(lane, candidates):
    return {
        name: median(row["fusion_span_us"].get(name, 0) for row in lane["requests"])
        for name in candidates
    }


def differential_order(summary):
    candidates = summary["candidates"]
    native, serial = (summary["lanes"][name] for name in ("native", "pass-off"))
    native_span, serial_span = (spans(lane, candidates) for lane in (native, serial))
    paired = set(native["ranked_fusions"]) & set(serial["ranked_fusions"])
    priorities = sorted(candidates, key=lambda name: (
        name not in paired,
        -(serial_span[name] - native_span[name]) if name in paired else 0,
        -native_span[name],
    ))
    return priorities, paired


def recommend(folder, budget):
    recorded = json.loads((folder / "summary.json").read_text())
    summary = verified_profile(folder, recorded["candidates"], ("native", "pass-off"))
    priorities, _ = differential_order(summary)
    return {
        "native-profile": summary["lanes"]["native"]["ranked_fusions"][:budget],
        "differential": priorities[:budget - 1],
    }


def evaluate_case(root, case, reference):
    candidates = reference["rankings"]["tasks"]
    summary = verified_profile(root / "profile" / case, candidates, ("native", "pass-off"))
    native, serial = (summary["lanes"][name] for name in ("native", "pass-off"))
    priorities, paired = differential_order(summary)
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


def panel(root, retrospective=False, available=None):
    groups = RETROSPECTIVE if retrospective else {"": SCREEN_REQUESTS}
    requests = {}
    for host in HOSTS:
        requests[host] = {}
        for folder, cases in groups.items():
            selected = cases if available is None else [case for case in cases if case in available[host]]
            if not selected:
                continue
            rows = evaluate(root / host / folder, selected)["requests"]
            requests[host].update(rows)
    return {"requests": requests,
            "aggregate": aggregate(row for host in requests.values() for row in host.values())}


def confirm(root, available=None):
    result = {}
    for host in HOSTS:
        folder = root / f"{host}-confirmation"
        cases = CONFIRM_CASES if available is None else available[host]
        result[host] = {}
        if not cases:
            continue
        rows = summarize(folder, transfer=True, cases=cases)["requests"]
        for case in cases:
            profile = folder / "profile" / case
            proposed = recommend(profile, 3)
            if proposed != json.loads((profile / "proposed.json").read_text()):
                raise ValueError(f"Saved recommendations differ for {host}/{case}")
            row = rows[case]
            tested = list(dict.fromkeys(name for prefix in proposed.values() for name in prefix))
            if tested != row["measured_candidates"]:
                raise ValueError(f"Timing run does not cover the recommendations for {host}/{case}")
            result[host][case] = {
                "proposed": proposed,
                "floor_ns": row["floor_ns"],
                "effects_ns": {name: row["median_effect_ns"][name] for name in tested},
                "best_resolved_ns": {
                    method: max((row["resolved"][name] for name in names if name in row["resolved"]), default=None)
                    for method, names in proposed.items()
                },
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--case", action="append")
    parser.add_argument("--panel", choices=("fresh", "retrospective", "confirmation"))
    parser.add_argument("--recommend", type=int, choices=BUDGETS, metavar="BUILDS",
                        help="Recommend caps from a profile folder without a reference sweep")
    parser.add_argument("--availability", type=Path, help="Replay only the cohorts listed in this manifest")
    args = parser.parse_args()
    if args.availability and args.panel not in ("fresh", "confirmation"):
        parser.error("--availability applies to the fresh and confirmation panels")
    available = json.loads(args.availability.read_text())[args.panel] if args.availability else None
    if args.recommend:
        if args.panel or args.case:
            parser.error("--recommend applies to a single profile folder")
        print(json.dumps(recommend(args.root, args.recommend), indent=2))
        return
    if args.panel and args.case:
        parser.error("--case applies to a single session")
    if args.panel == "confirmation":
        report = confirm(args.root, available)
    elif args.panel:
        report = panel(args.root, args.panel == "retrospective", available)
    else:
        report = evaluate(args.root, args.case or SCREEN_REQUESTS)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
