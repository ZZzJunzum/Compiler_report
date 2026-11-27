"""Archive the verified CC core-scaling and request-shape cohorts."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_partition import CODE, EXACT_SUFFIXES, write_evidence

EXTRA_CODE = ("fusionscope/cc2027/scaling_report.py", "fusionscope/cc2027/runtime_trace.py",
              "fusionscope/cc2027/budget_comparison.py")
COMPLETE_CASES = ("bert-ffn-s64", "bert-attention-s64", "squeezenet11-b4")


def package(root, output):
    repo = Path(__file__).resolve().parents[1]
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name in dict.fromkeys((*CODE, *EXTRA_CODE)):
            write_evidence(archive, repo / name, name)
        for host in ("amd", "intel"):
            for experiment in ("scaling", "transfer"):
                folder = root / host / f"cc-20261127-{experiment}"
                for path in sorted(folder.rglob("*")):
                    if not path.is_file():
                        continue
                    rel = path.relative_to(folder)
                    if experiment == "transfer" and (len(rel.parts) < 2 or rel.parts[1] not in COMPLETE_CASES):
                        continue
                    if path.name.endswith(EXACT_SUFFIXES) or path.name in (
                        "run.json", "summary.json", "native.hlo", "input.mlir"
                    ):
                        write_evidence(archive, path, f"{host}/{experiment}/{rel}")
                if experiment == "transfer":
                    write_evidence(archive, folder / "complete-cases.json", f"{host}/transfer/summary.json")
                    write_evidence(archive, folder / "complete-rankings.json", f"{host}/transfer/ranking.json")
        archive.writestr("README.md", """# Expanded CPU evaluation
Repeat these commands for amd and intel:

    python -m fusionscope.cc2027.scaling_report amd/scaling
    python -m fusionscope.cc2027.diagnostic_budget --out amd/transfer --transfer --only bert-ffn-s64 --only bert-attention-s64 --only squeezenet11-b4
    python -m fusionscope.cc2027.budget_comparison amd/transfer/summary.json --traces amd/transfer/profile

Each command reproduces the corresponding saved JSON. The transfer archive
contains the three completed shape cohorts included in the manuscript.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.root, args.output)
