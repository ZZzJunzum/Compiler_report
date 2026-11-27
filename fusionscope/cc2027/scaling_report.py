"""Replay the two-, four- and eight-core timing and code audits."""
import argparse
import json
from pathlib import Path

from fusionscope.cc2027.partition_probe import MODES, partition_count, summarize
from fusionscope.ispass2027.compiler_audit import artifact_sets, changes, functions, signatures

AFFINITIES = {"two": 2, "four": 4, "eight": 8}


def report(root):
    results = summarize(root, 5, AFFINITIES)
    for affinity, cases in results.items():
        for case, row in cases.items():
            directory = root / "audit" / affinity / case
            record = json.loads((directory / "run.json").read_text())
            if len(record["affinity"]) != AFFINITIES[affinity] or row["kernels"] != record["kernels"]:
                raise ValueError(f"Mismatched audit for {affinity}/{case}")
            files = {mode: artifact_sets(directory / "compiler" / mode) for mode in MODES}
            audited = {}
            for mode in MODES[1:]:
                llvm = changes(functions(files["native"]), functions(files[mode]))
                byte_diff = changes(signatures(files["native"]), signatures(files[mode]))
                if record["audit"][mode] != {"functions": llvm, "objects_and_reports": byte_diff}:
                    raise ValueError(f"Replayed code differs for {affinity}/{case}/{mode}")
                audited[mode] = sorted(llvm)
            selected = {row["target"].replace("-", "_")}
            if {name.replace("-", "_") for name in audited["target-off"]} - selected:
                raise ValueError(f"Unexpected scoped code for {affinity}/{case}")
            cases[case] = {
                "tasks": partition_count(row["kernels"]["native"][row["target"]]),
                "deltas": {name: values["ns"] for name, values in row["deltas"].items()},
                "paired_ns": {name: values["paired_ns"] for name, values in row["deltas"].items()},
                "floor_ns": row["alias_floor_ns"], "functions_changed": audited,
                "collateral_resolved": row["collateral_delta_resolved"],
                "direction_reversal": row["direction_reversal"],
            }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(report(parser.parse_args().root), indent=2))
