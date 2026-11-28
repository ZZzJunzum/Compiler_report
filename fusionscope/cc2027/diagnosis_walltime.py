"""Time independent native and differential diagnosis through verification."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

from fusionscope.cc2027.budget_comparison import verified_profile
from fusionscope.cc2027.diagnostic_budget import PROCESSES, save, summarize
from fusionscope.cc2027.differential_screen import differential_order

CASES = ("regnetx-400mf-logits", "squeezenet11-logits")
METHODS = ("native", "differential")
BUDGET = 3
REPEATS = 3


def prefix(profile, method):
    stored = json.loads((profile / "summary.json").read_text())
    lanes = ("native", "pass-off") if method == "differential" else ("native",)
    profile_data = verified_profile(profile, stored["candidates"], lanes)
    if method == "differential":
        return differential_order(profile_data)[0][:BUDGET - 1]
    return profile_data["lanes"]["native"]["ranked_fusions"][:BUDGET]


def trial(out, case, assets, method):
    def run(module, *args):
        subprocess.run([sys.executable, "-B", "-m", f"fusionscope.cc2027.{module}", *args], check=True)

    out.mkdir(parents=True)
    start = perf_counter_ns()
    profile = out / "profile" / case
    args = ("--assets", str(assets), "--case", case)
    run("runtime_trace", *args, "--out", str(profile),
        "--global-only" if method == "differential" else "--native-only")
    selected = prefix(profile, method)
    if not selected:
        raise ValueError(f"{method} yielded no candidate in the prescribed cohort {case}")
    save(out / "prefix.json", selected)
    profiled = perf_counter_ns()
    options = (*args, "--scoped-only", *(x for name in selected for x in ("--candidate", name)))
    run("diagnostic_budget", *options, "--audit", "--out", str(out / "audit" / case))
    audited = perf_counter_ns()
    for process in range(PROCESSES):
        run("diagnostic_budget", *options, "--process", str(process), "--out",
            str(out / "timing" / case / f"p{process}"))
    timed = perf_counter_ns()
    result = summarize(out, transfer=True, cases=(case,))["requests"][case]
    costs = {"profile_and_rank": profiled - start, "scope_audit": audited - profiled,
             "repeat_and_validate": timed - audited, "summarize": perf_counter_ns() - timed}
    save(out / "costs.json", costs)
    save(out / "verified.json", result["resolved"])


def replay(root):
    results = {}
    for case in CASES:
        results[case] = {method: [] for method in METHODS}
        for method in METHODS:
            for repeat in range(REPEATS):
                folder = root / case / str(repeat) / method
                selected = prefix(folder / "profile" / case, method)
                verified = summarize(folder, transfer=True, cases=(case,))["requests"][case]
                recorded = json.loads((folder / "prefix.json").read_text())
                if recorded != selected or verified["measured_candidates"] != selected:
                    raise ValueError(f"Candidate prefix changed for {case}/{repeat}/{method}")
                if verified["resolved"] != json.loads((folder / "verified.json").read_text()):
                    raise ValueError(f"Timings did not reproduce the diagnosis for {case}/{repeat}/{method}")
                costs = json.loads((folder / "costs.json").read_text())
                results[case][method].append({"phases_ns": costs, "total_ns": sum(costs.values()),
                    "selected": selected, "floor_ns": verified["floor_ns"], "resolved": verified["resolved"]})
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--assets", type=Path)
    args = p.parse_args()
    if args.assets is None:
        print(json.dumps(replay(args.root), indent=2, allow_nan=False))
    else:
        for case_index, case in enumerate(CASES):
            for repeat in range(REPEATS):
                order = METHODS if (case_index + repeat) % 2 == 0 else METHODS[::-1]
                for method in order:
                    print(case, repeat, method, flush=True)
                    trial(args.root / case / str(repeat) / method, case, args.assets, method)
        save(args.root / "summary.json", replay(args.root))
