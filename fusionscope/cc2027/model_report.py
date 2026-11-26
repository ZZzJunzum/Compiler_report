"""Reconstruct the real-model CC cohort from compiled artifacts and raw rounds."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles

from fusionscope.cc2027.partition_probe import (
    ALIASES, CALIBRATION_PAIRS, MODEL_CASES, MODES, partition_count, reduction_candidates, structure,
)
from fusionscope.ispass2027.compiler_audit import artifact_sets, changes, functions, signatures


def report(root, cases=MODEL_CASES):
    result = {}
    for case in cases:
        folders = [root / "timing" / case / f"p{i}" for i in range(5)]
        audit_dir = root / "audit" / case
        runs = [json.loads((p / "run.json").read_text()) for p in folders]
        audit = json.loads((audit_dir / "run.json").read_text())
        candidates = reduction_candidates((folders[0] / "probe.hlo").read_text())
        for i, (folder, run) in enumerate(zip(folders, runs, strict=True)):
            if (run["case"] != case or run["process"] != i or run["affinity"] != runs[0]["affinity"]
                    or run["sha256"] != runs[0]["sha256"]
                    or reduction_candidates((folder / "probe.hlo").read_text()) != candidates):
                raise ValueError(f"Inconsistent model cohort for {case}")
        if (audit["sha256"] != runs[0]["sha256"]
                or reduction_candidates((audit_dir / "probe.hlo").read_text()) != candidates):
            raise ValueError(f"Audit target discovery differs for {case}")
        model = {"candidates": candidates, "processes": len(runs), "affinity": runs[0]["affinity"],
                 "probe_build_ns": median(r["probe_build_ns"] for r in runs),
                 "selection_ns": median(r["selection_ns"] for r in runs),
                 "fixture_sha256": runs[0]["sha256"]}
        if len(candidates) != 1:
            result[case] = model
            continue
        target, = candidates
        for run in runs:
            if (run["target"] != target or run["kernels"] != audit["kernels"]
                    or set(run["validation_max_abs_error"]) != set(MODES)
                    or set(run["timings_ns"]) != set((*MODES, *ALIASES))
                    or run["rounds"] != 64 or run["warmup"] != 12
                    or any(len(vals) != 64 for vals in run["timings_ns"].values())):
                raise ValueError(f"Inconsistent timing or validation record for {case}")
        for folder, run in zip(folders, runs, strict=True):
            if hashlib.sha256((folder / "input.mlir").read_bytes()).hexdigest() != run["stablehlo_sha256"]:
                raise ValueError(f"StableHLO fingerprint differs for {case}")
            for mode in MODES:
                if structure((folder / f"{mode}.hlo").read_text()) != run["kernels"][mode]:
                    raise ValueError(f"Saved HLO differs from measurement for {case}/{mode}")
        files = {mode: artifact_sets(audit_dir / "compiler" / mode) for mode in MODES}
        for mode in MODES[1:]:
            rebuilt = {"objects_and_reports": changes(signatures(files["native"]), signatures(files[mode])),
                       "functions": changes(functions(files["native"]), functions(files[mode]))}
            if rebuilt != audit["audit"][mode]:
                raise ValueError(f"Compiler artifact mismatch for {case}/{mode}")
        tasks = partition_count(runs[0]["kernels"]["native"][target])
        scoped = audit["audit"]["target-off"]
        expected = {target} if tasks > 1 else set()
        changed_objects = {name for name in scoped["objects_and_reports"] if name.endswith(".o")}
        if set(scoped["functions"]) != expected or len(changed_objects) != len(expected):
            raise ValueError(f"Scoped compiler audit failed for {case}")
        rows = [{key: median(vals) for key, vals in r["timings_ns"].items()} for r in runs]
        floor = quantiles([abs(median(row[a] - row[b] for row in rows))
                           for a, b in CALIBRATION_PAIRS], n=20, method="inclusive")[-1]
        pairs = (("target-off", "native"), ("pass-off", "native"), ("pass-off", "target-off"))
        model.update(
            tasks=tasks,
            floor_ns=floor,
            median_ns={mode: median(r[mode] for r in rows) for mode in MODES},
            effects_ns={f"{a}_minus_{b}": median(row[a] - row[b] for row in rows) for a, b in pairs},
            scoped_build_ns=median(r["build_ns"]["target-off"] for r in runs),
            function_changes={mode: sorted(audit["audit"][mode]["functions"]) for mode in MODES[1:]},
            object_changes={mode: sorted(name for name in audit["audit"][mode]["objects_and_reports"]
                                         if name.endswith(".o")) for mode in MODES[1:]},
        )
        result[case] = model
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--case", choices=MODEL_CASES, action="append")
    args = parser.parse_args()
    print(json.dumps(report(args.session, args.case or MODEL_CASES), indent=2, allow_nan=False))
