"""Verify archived CC runs and reconstruct the evidence for each host."""
import argparse
import json
from pathlib import Path

from fusionscope.cc2027.partition_localize import summarize as summarize_localize
from fusionscope.cc2027.partition_probe import CASES, MODES, partition_count, summarize
from fusionscope.ispass2027.compiler_audit import artifact_sets, changes, functions, signatures


def check_host(panel, localization):
    verified = summarize(panel, 5)
    if verified != json.loads((panel / "summary.json").read_text()):
        raise ValueError("Reconstructed timing differs")
    localized = summarize_localize(localization)
    if localized != json.loads((localization / "summary.json").read_text()):
        raise ValueError("Reconstructed localization differs")
    result = {"cells": {}, "localization": localized}
    for affinity, cases in verified.items():
        result["cells"][affinity] = {}
        for case in CASES:
            folder = panel / "audit" / affinity / case
            audit = json.loads((folder / "run.json").read_text())
            row = cases[case]
            target = row["target"]
            if (audit["target"] != target or audit["case"] != case
                    or audit["kernels"] != row["kernels"]):
                raise ValueError(f"Audit configuration differs in {affinity}/{case}")
            files = {mode: artifact_sets(folder / "compiler" / mode) for mode in MODES}
            scoped = audit["audit"]["target-off"]
            expected_changes = {target} if partition_count(row["kernels"]["native"][target]) > 1 else set()
            function_changes = {name.replace("-", "_") for name in scoped["functions"]}
            object_changes = [name for name in scoped["objects_and_reports"] if name.endswith(".o")]
            if function_changes != {x.replace("-", "_") for x in expected_changes}:
                raise ValueError(f"Unexpected scoped function differences in {affinity}/{case}")
            if len(object_changes) != len(expected_changes):
                raise ValueError(f"Unexpected scoped object differences in {affinity}/{case}")
            for mode in MODES[1:]:
                expected = {"objects_and_reports": changes(signatures(files["native"]), signatures(files[mode])),
                            "functions": changes(functions(files["native"]), functions(files[mode]))}
                if audit["audit"][mode] != expected:
                    raise ValueError(f"Artifact signatures differ in {affinity}/{case}/{mode}")
            result["cells"][affinity][case] = {
                "native_target_tasks": partition_count(row["kernels"]["native"][target]),
                "scoped_functions": sorted(scoped["functions"]),
                "pass_off_functions": sorted(audit["audit"]["pass-off"]["functions"]),
                "latency": {name: values["ns"] for name, values in row["deltas"].items()},
                "floor_ns": row["alias_floor_ns"],
                "reversal": row["direction_reversal"],
                "collateral_resolved": row["collateral_delta_resolved"],
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("localization", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_host(args.panel, args.localization), indent=2))


if __name__ == "__main__":
    main()
