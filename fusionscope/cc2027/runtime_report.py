"""Compare captured CPU execution events and archived scheduled entry instructions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from fusionscope.cc2027.runtime_trace import analyze
from fusionscope.hlo import Module


def report(traces, panel, models):
    cases = {
        "maxabs-large-heavy": panel / "audit/four/maxabs-large-heavy",
        **{name: models / "audit" / name for name in ("bert-attention-s16", "bert-attention-s128", "resnet18-b1")},
    }
    results = {}
    for case, audit in cases.items():
        folder = traces / case
        profile = json.loads((folder / "summary.json").read_text())
        kernels = json.loads((audit / "run.json").read_text())["kernels"]
        schedules, modes = {}, {}
        for mode, lane in profile["lanes"].items():
            hlo = Module((audit / f"{mode}.hlo").read_text())
            schedules[mode] = [(x.name, x.kind) for x in hlo.comps[hlo.entry]]
            trace, = (folder / mode).rglob("perfetto_trace.json.gz")
            rebuilt = analyze(trace, profile["candidates"], len(lane["requests"]))
            rows = rebuilt["requests"]
            counters = [Counter(row["observed_hlo_order"]) for row in rows]
            observed_assignments = {name: row["partitions"] or [1] for name, row in kernels[mode].items()}
            modes[mode] = {
                "requests": len(rows),
                "observed_hlo_counts": sorted(set(sum(row.values()) for row in counters)),
                "distinct_observed_start_orders": len({tuple(row["observed_hlo_order"]) for row in rows}),
                "threadpool_start_median": median(row["dispatch_and_copy_events"].get(
                    "ThreadpoolListener::StartRegion", 0) for row in rows),
                "target_assignment": {name: observed_assignments[name] for name in profile["selected"]},
            }
        results[case] = {
            "scheduled_entry_sequence_matches": {key: schedules[key] == schedules["native"] for key in modes},
            "modes": modes,
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.traces, args.panel, args.models), indent=2))
