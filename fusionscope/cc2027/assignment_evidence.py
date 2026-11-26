"""Rebuild the pre-assignment equality and archived selector coverage checks."""
import argparse
import json
from pathlib import Path

from fusionscope.cc2027.partition_probe import CASES, MODEL_CASES, partition_count, reduction_candidates, structure


def pre_assignment(folder, cases):
    checked = 0
    for name in cases:
        compiler = folder / name / "compiler"
        native, = (compiler / "native").glob("*.before_cpu-parallel-task-assigner.txt")
        scoped, = (compiler / "target-off").glob("*.before_cpu-parallel-task-assigner.txt")
        if native.read_bytes() != scoped.read_bytes():
            raise ValueError(f"Pre-assignment HLO differs in {compiler.parent}")
        checked += 1
    return checked


def coverage(folder, cases, filename):
    rows = {}
    for case in cases:
        hlo = (folder / case / filename).read_text()
        kernels = structure(hlo)
        rows[case] = {name: partition_count(kernels[name]) for name in reduction_candidates(hlo)}
    return rows


def report(panels, model_cohorts, vision_cohorts):
    result = {}
    for host, panel in zip(("amd", "intel"), panels, strict=True):
        result[f"{host}_synthetic_pre_assignment_pairs"] = sum(
            pre_assignment(panel / "audit" / affinity, CASES) for affinity in ("one", "four")
        )
    for label, cohort in zip(("intel_a", "intel_b"), model_cohorts, strict=True):
        result[f"{label}_model_pre_assignment_pairs"] = pre_assignment(cohort / "audit", MODEL_CASES)
        result[f"{label}_model_candidates"] = coverage(cohort / "audit", MODEL_CASES, "native.hlo")
    for host, cohort in zip(("amd", "intel"), vision_cohorts, strict=True):
        result[f"{host}_vision_candidates"] = coverage(
            cohort, ("squeezenet11/p0", "mobilenetv2/p0"), "J.hlo"
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", nargs=2, required=True, type=Path, metavar=("AMD", "INTEL"))
    parser.add_argument("--models", nargs=2, required=True, type=Path, metavar=("INTEL_A", "INTEL_B"))
    parser.add_argument("--vision", nargs=2, required=True, type=Path, metavar=("AMD", "INTEL"))
    args = parser.parse_args()
    print(json.dumps(report(args.panels, args.models, args.vision), indent=2))
