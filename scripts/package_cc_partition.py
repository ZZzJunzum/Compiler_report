"""Package the anonymous CC partition measurements and compiler evidence."""
import argparse
import gzip
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile


CODE = (
    "fusionscope/__init__.py",
    "fusionscope/hlo.py",
    "fusionscope/ispass2027/__init__.py",
    "fusionscope/ispass2027/compiler_audit.py",
    "fusionscope/cc2027/partition_probe.py",
    "fusionscope/cc2027/partition_localize.py",
    "fusionscope/cc2027/partition_report.py",
    "fusionscope/cc2027/model_report.py",
    "fusionscope/cc2027/fusion_interaction.py",
    "fusionscope/cc2027/diagnostic_budget.py",
    "fusionscope/cc2027/efficientnet_request.py",
    "fusionscope/cc2027/vision_requests.py",
    "fusionscope/cc2027/allocation_report.py",
    "fusionscope/cc2027/assignment_evidence.py",
    "fusionscope/cc2027/budget_comparison.py",
    "fusionscope/cc2027/runtime_trace.py",
    "fusionscope/cc2027/runtime_report.py",
    "fusionscope/cc2027/version_probe.py",
    "fusionscope/ispass2027/grouping_benchmark.py",
    "fusionscope/ispass2027/cross_backend.py",
    "fusionscope/ispass2027/request.py",
    "fusionscope/ispass2027/bert_block.py",
    "fusionscope/ispass2027/vision_request.py",
    "fusionscope/ispass2027/grouped_counts.py",
    "fusionscope/ispass2027/narrow_counts.py",
    "fusionscope/ispass2027/telemetry.py",
    "fusionscope/cpu_cost/workloads.py",
    "fusionscope/partition/workloads.py",
    "fusionscope/axis_probe/design.py",
    "fusionscope/graphs.py",
    "fusionscope/common.py",
    "docs/plans/axis_probe_manifest.json",
    "docs/plans/partition_boundary.json",
    "protocol.json",
    "patches/xla/fusion-partition-cap.patch",
    "scripts/check_cc_target_selection.py",
)
PRE_ASSIGNMENT = "before_cpu-parallel-task-assigner.txt"
EXACT_SUFFIXES = (".o", "ir-with-opt.ll", "buffer-assignment.txt", "memory-usage-report.txt")
IDENTIFIERS = re.compile(rb"fangerqi|/mnt/ssd|/mnt/data2|gpu003|CVLL|/Users/mac|ZZzJunzum|timzyfang",
                         re.IGNORECASE)
HLO_PREFIX = re.compile(rb'"[^"\n]*/fusionscope/')


def write_evidence(archive, path, name):
    data = path.read_bytes()
    if path.suffix == ".hlo" or path.name.endswith(PRE_ASSIGNMENT):
        data = HLO_PREFIX.sub(b'"fusionscope/', data)
    if IDENTIFIERS.search(data):
        raise ValueError(f"Found a host identifier in {path}")
    archive.writestr(name, data)


def write_traces(archive, folder, name):
    summary = json.loads((folder / "summary.json").read_text())
    for lane in summary["lanes"]:
        source, = (folder / lane).rglob("perfetto_trace.json.gz")
        with gzip.open(source, "rt") as stream:
            original = json.load(stream)["traceEvents"]
        # The CPU report uses complete events, their names and optional HLO labels.
        events = []
        for row in original:
            if row.get("ph") != "X":
                continue
            label = row["name"]
            if IDENTIFIERS.search(label.encode()):
                label = HLO_PREFIX.sub(b'"fusionscope/', label.encode()).decode()
                label = re.sub(r"^\$[^ ]+[/\\]([^/\\ ]+\.py:)", r"$\1", label)
                if IDENTIFIERS.search(label.encode()):
                    label = "<anonymous host event>"
            entry = {"ph": "X", "name": label, "ts": row["ts"], "dur": row["dur"]}
            op = row.get("args", {}).get("hlo_op")
            if op is not None:
                entry["args"] = {"hlo_op": op}
            events.append(entry)
        packed = json.dumps({"traceEvents": events}, separators=(",", ":")).encode()
        if IDENTIFIERS.search(packed):
            raise ValueError(f"Found a host identifier in {folder.name}/{lane}")
        archive.writestr(f"{name}/{lane}/perfetto_trace.json.gz", gzip.compress(packed, mtime=0))
    write_evidence(archive, folder / "summary.json", f"{name}/summary.json")


def package(raw, output, vision=None, budgets=(), traces=None, amd_traces=None, amd_spotcheck=False):
    worktree = Path(__file__).resolve().parents[1]
    sessions = [
        (f"{label}/{phase}", f"cc-20261124-{host}-{suffix}")
        for label, host in (("amd", "school"), ("intel", "company"))
        for phase, suffix in (("panel", "v1"), ("localization", "localize"))
    ]
    sessions.extend((
        ("intel/models", "cc-20261125-company-model-v1"),
        ("intel/models-repeat", "cc-20261125-company-model-repeat"),
        ("intel/interaction-a", "cc-20261125-factorial-a"),
        ("intel/interaction-b", "cc-20261125-factorial-b"),
    ))
    if amd_spotcheck:
        sessions.append(("amd/model-spotcheck", "cc-model-amd-a"))
    for label in budgets:
        session = "cc-20261126-budget-school" if label == "amd" else "cc-20261126-budget-v2"
        sessions.append((f"{label}/budget", session))
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name in CODE:
            data = (worktree / name).read_bytes()
            if IDENTIFIERS.search(data):
                raise ValueError(f"Found a host identifier in {name}")
            archive.writestr(name, data)
        for destination, session in sessions:
            folder = raw / session
            if not (folder / "finished.txt").is_file():
                raise ValueError(f"Incomplete experiment: {folder}")
            for path in sorted(folder.rglob("*")):
                if not path.is_file():
                    continue
                include_snapshot = (
                    destination.split("/")[1] in ("panel", "models", "models-repeat")
                    and path.parent.name in ("native", "target-off")
                    and path.name.endswith(PRE_ASSIGNMENT)
                )
                if not (path.name.endswith(EXACT_SUFFIXES) or path.suffix in (".hlo", ".json")
                        or path.name == "input.mlir" or include_snapshot):
                    continue
                write_evidence(archive, path, f"{destination}/{path.relative_to(folder)}")
        extra_replay = ""
        if vision is not None:
            for label, cohort in zip(("amd", "intel"), vision, strict=True):
                for case in ("squeezenet11/p0/J.hlo", "mobilenetv2/p0/J.hlo"):
                    write_evidence(archive, cohort / case, f"{label}/vision/{case}")
            extra_replay += ("    python -m fusionscope.cc2027.assignment_evidence --panels amd/panel intel/panel"
                             " --models intel/models intel/models-repeat --vision amd/vision intel/vision\n")
        if amd_spotcheck:
            extra_replay += ("    python -m fusionscope.cc2027.model_report amd/model-spotcheck "
                             "--case bert-attention-s16 --case bert-attention-s128 --case resnet18-b1\n")
        for label in budgets:
            extra_replay += f"    python -m fusionscope.cc2027.diagnostic_budget --out {label}/budget\n"
        if traces is not None:
            for folder in sorted(traces.iterdir()):
                if (folder / "summary.json").is_file():
                    write_traces(archive, folder, f"intel/runtime/{folder.name}")
            extra_replay += "    python -m fusionscope.cc2027.runtime_report intel/runtime intel/panel intel/models\n"
            if "intel" in budgets:
                extra_replay += ("    python -m fusionscope.cc2027.budget_comparison intel/budget/summary.json "
                                 "--traces intel/runtime\n")
        if amd_traces is not None:
            for case in ("bert-attention-s128", "resnet18-b1", "squeezenet11", "mobilenetv2"):
                write_evidence(archive, amd_traces / case / "summary.json", f"amd/runtime/{case}/summary.json")
            if "amd" not in budgets:
                write_evidence(archive, worktree / "results/cc2027/partition/diagnostic-budget-amd.json",
                               "amd/budget-summary.json")
                extra_replay += ("    python -m fusionscope.cc2027.budget_comparison amd/budget-summary.json"
                                 " --traces amd/runtime\n")
                extra_replay += ("\nThe AMD budget summary was independently rebuilt from its raw remote "
                                 "cohort. This archive contains the full Intel cap sweep and the "
                                 "AMD profiling summaries.\n")
            else:
                extra_replay += ("    python -m fusionscope.cc2027.budget_comparison amd/budget/summary.json"
                                 " --traces amd/runtime\n")
        archive.writestr("README.md", """# Scoped XLA CPU task assignment
Python 3.12 or newer can recompute the reports from the recorded timings and byte-exact LLVM and object files.

    python -m fusionscope.cc2027.partition_report amd/panel amd/localization
    python -m fusionscope.cc2027.partition_report intel/panel intel/localization
    python -m fusionscope.cc2027.model_report intel/models
    python -m fusionscope.cc2027.model_report intel/models-repeat
    python -m fusionscope.cc2027.fusion_interaction --out intel/interaction-a
    python -m fusionscope.cc2027.fusion_interaction --out intel/interaction-b
    python -m fusionscope.cc2027.allocation_report amd/panel intel/models
""" + extra_replay + """
The drivers compile with JAX 0.9.0.1 and jaxlib built at XLA
bb760b047bdbfeff962f0366ad5cc782c98657e0 with the bundled cap patch.
The benchmark generates its own NumPy 2.3.5 inputs. On Linux, set
JAX_PLATFORMS=cpu and use taskset to select physical cores. The driver help
includes individual timing, audit and cohort summary commands.

The replay includes scheduled HLO with repository-relative source paths
and compiler and timing evidence from the synthetic and model cohorts.
Model fixture SHA-256 values are in the timing records. Recompiling a
model requires the corresponding fixture under assets/requests-replication.
Host environment files and model weights are omitted from this archive.
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vision", nargs=2, type=Path, metavar=("AMD", "INTEL"),
                        help="Archive the native vision HLO used for the selector coverage check")
    parser.add_argument("--budget", choices=("amd", "intel"), action="append", default=[])
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--amd-traces", type=Path)
    parser.add_argument("--amd-spotcheck", action="store_true")
    args = parser.parse_args()
    package(args.raw, args.output, args.vision, args.budget, args.traces, args.amd_traces,
            args.amd_spotcheck)


if __name__ == "__main__":
    main()
