"""Join the full cap sweep with a separately profiled native candidate ordering."""
import argparse
import json
from pathlib import Path

from fusionscope.cc2027.runtime_trace import analyze


def verified_profile(folder, candidates, lanes=("native",)):
    summary = json.loads((folder / "summary.json").read_text())
    if summary["candidates"] != candidates:
        raise ValueError(f"Profile candidate order changed for {folder.name}")
    for lane in lanes:
        profile = summary["lanes"][lane]
        traces = list((folder / lane).rglob("perfetto_trace.json.gz"))
        if not traces:
            continue
        trace, = traces
        rebuilt = analyze(trace, candidates, len(profile["requests"]))
        if (rebuilt["ranked_fusions"] != profile["ranked_fusions"]
                or [r["fusion_span_us"] for r in rebuilt["requests"]]
                != [r["fusion_span_us"] for r in profile["requests"]]):
            raise ValueError(f"Trace does not reproduce the {lane} ranking for {folder.name}")
    return summary


def native_profile(folder, candidates):
    return verified_profile(folder, candidates)["lanes"]["native"]


def compare(budget, traces=None):
    report = {}
    for case, entry in budget["requests"].items():
        inspect = list(entry["rankings"]["tasks"])
        profile = None if traces is None else native_profile(traces / case, inspect)
        if profile is not None and profile["candidate_count"] != len(inspect):
            raise ValueError(f"Profile candidate count changed for {case}")
        resolved = entry["resolved"]
        best = max(resolved.values(), default=None)
        best_name = max(resolved, key=resolved.get, default=None)
        if profile is not None and set(profile["ranked_fusions"]) - set(inspect):
            raise ValueError(f"Profiler includes kernels outside candidate set for {case}")
        strategies = {key: {limit: result["fraction_of_best"] for limit, result in prefix.items()}
                      for key, prefix in entry["budgets"].items()}
        if profile is not None:
            strategies["profile"] = {}
            for limit in (1, 3):
                found = max((resolved.get(name, 0) for name in profile["ranked_fusions"][:limit]), default=0)
                strategies["profile"][str(limit)] = found / best if best else None
        report[case] = {"candidates": len(inspect), "resolved": len(resolved),
                        "best_fusion": best_name, "best_effect_ns": best, "floor_ns": entry["floor_ns"],
                        "whole_pass_ns": entry["median_effect_ns"]["pass-off"],
                        "native_repeat_ns": entry["median_effect_ns"]["native-repeat"],
                        "annotation_only_caps": sum(not entry["audit"][name]["functions"] for name in inspect),
                        "fractions": strategies, "prefix_build_ns": {key: {limit: result["build_ns"]
                              for limit, result in prefix.items()} for key, prefix in entry["budgets"].items()},
                        "sweep_build_ns": entry["sweep_build_ns"],
                        "profiling_capture_ns": None if profile is None else profile["capture_and_export_ns"],
                        "profiled_candidates": None if profile is None else len(profile["ranked_fusions"])}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budget", type=Path)
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.budget.read_text()), args.traces), indent=2, allow_nan=False))
