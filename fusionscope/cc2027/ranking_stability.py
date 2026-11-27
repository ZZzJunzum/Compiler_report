"""Recompute the descriptive cap ranking after omitting each process in turn."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from fusionscope.cc2027.diagnostic_budget import PROCESSES, summarize
from fusionscope.cc2027.partition_probe import ALIASES


def omission_report(root, case):
    trial = summarize(root, transfer=True, cases=[case])["requests"][case]
    native_lanes = ("native", *ALIASES)
    baselines = []
    for process in range(PROCESSES):
        path = root / "timing" / case / f"p{process}" / "run.json"
        timings = json.loads(path.read_text())["timings_ns"]
        baselines.append({lane: median(timings[lane]) for lane in native_lanes})
    rows = []
    for omitted in range(PROCESSES):
        retained = [process for process in range(PROCESSES) if process != omitted]
        floor = max(abs(median(baselines[i][a] - baselines[i][b] for i in retained))
                    for a, b in combinations(native_lanes, 2))
        resolved = {}
        for name in trial.get("measured_candidates", trial["rankings"]["tasks"]):
            effects = [trial["effects_ns"][name][i] for i in retained]
            delta = median(effects)
            if (trial["audit"][name]["functions"] and delta > floor
                    and sum(effect > 0 for effect in effects) >= len(retained) - 1):
                resolved[name] = delta
        top = max(resolved, key=resolved.get, default=None)
        rows.append({"omitted_process": omitted, "floor_ns": floor, "top": top,
                     "resolved": resolved})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("case")
    args = parser.parse_args()
    print(json.dumps(omission_report(args.root, args.case), indent=2, allow_nan=False))
