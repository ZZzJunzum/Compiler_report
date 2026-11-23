"""Summarize paired full-request timing and separate buffer evidence."""

import argparse
import json
from itertools import combinations
from pathlib import Path
import re
from statistics import median, quantiles


def summarize(root, count):
    results = {}
    for manifest in sorted(root.glob("*.json")):
        if manifest.name == "summary.json":
            continue
        case = root / manifest.stem
        meta = json.loads(manifest.read_text())
        rows = [json.loads(path.read_text()) for path in sorted(case.glob("p*/measurement.json"))]
        if {r["process_index"] for r in rows} != set(range(count)) or len(rows) != count:
            raise ValueError(f"Incomplete process set for {case}")
        if any(r["fixture_sha256"] != meta["fixture_sha256"] or r["dump_compiler"] for r in rows):
            raise ValueError(f"Wrong input or timing mode for {case}")

        def paired(left, right):
            return median(r["median_ns"][left] - r["median_ns"][right] for r in rows)

        def budget(key, calls, baseline):
            return median(
                (r["build_ns"][key] + calls * r["median_ns"][key])
                / (r["build_ns"][baseline] + calls * r["median_ns"][baseline])
                for r in rows
            )

        keys = sorted(rows[0]["build_ns"])
        floors = {}
        for key in ("J", "S", "V0"):
            aliases = (key, *(f"{key}-aa{index}" for index in range(1, 4)))
            if all(alias in rows[0]["median_ns"] for alias in aliases):
                floors[key] = quantiles(
                    [abs(paired(a, b)) for a, b in combinations(aliases, 2)],
                    n=20, method="inclusive",
                )[-1]
        evidence = {}
        for key in keys:
            candidates = list((case / "evidence" / "compiler" / key).glob("*buffer-assignment.txt"))
            if len(candidates) != 1:
                raise ValueError(f"Expected one allocation report for {case}/{key}")
            text = candidates[0].read_text().split("Used values:", 1)[0]
            temp = sum(int(m) for m in re.findall(r"^allocation \d+: size (\d+).*preallocated-temp:", text, re.M))
            evidence[key] = {"planned_temp_bytes": temp}
        results[case.name] = {
            "affinity": rows[0]["affinity"], "processes": count, "rounds": rows[0]["rounds"],
            "latency_median_ns": {key: median(r["median_ns"][key] for r in rows) for key in keys},
            "delta_vs_main_only_ns": {key: paired(key, "V0") for key in keys if key != "V0"},
            "delta_vs_joint_ns": {key: paired(key, "J") for key in keys if key not in ("V0", "J")},
            "aa_floor_ns": floors, "ratio_to_joint_1000": {key: budget(key, 1000, "J") for key in keys if key != "V0"},
            "evidence": evidence,
        }
    if not results:
        raise ValueError(f"No request results at {root}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--processes", type=int, required=True)
    options = parser.parse_args()
    summary = summarize(options.session, options.processes)
    with (options.session / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
