"""Package and verify anonymous follow-up diagnosis evidence."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_expansion import write_session
from package_cc_partition import CODE, write_evidence
from fusionscope.cc2027 import diagnosis_walltime as walltime
from fusionscope.cc2027.efficientnet_request import CASE


def package(kind, root, output, fixture):
    repo = Path(__file__).resolve().parents[1]
    extra_code = ("fusionscope/cc2027/differential_screen.py", "fusionscope/cc2027/diagnosis_walltime.py",
                  "scripts/export_cc_efficientnet.py", "scripts/run_cc_screen_replication.sh")
    if not (root / "finished.txt").is_file():
        raise ValueError("Experiment is incomplete")
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name in (*CODE, *extra_code):
            write_evidence(archive, repo / name, name)
        if kind == "walltime":
            report = json.loads((root / "summary.json").read_text())
            if walltime.replay(root) != report:
                raise ValueError("Raw records disagree with the wall-time summary")
            write_evidence(archive, root / "summary.json", "summary.json")
            for case in walltime.CASES:
                for repeat in range(walltime.REPEATS):
                    for method in walltime.METHODS:
                        trial = f"{case}/{repeat}/{method}"
                        folder = root / trial
                        for name in ("prefix.json", "costs.json", "verified.json"):
                            write_evidence(archive, folder / name, f"{trial}/{name}")
                        write_session(archive, folder, trial, (case,))
            command = "python -m fusionscope.cc2027.diagnosis_walltime ."
        else:
            write_evidence(archive, root / f"{CASE}-report.json", "summary.json")
            write_evidence(archive, fixture, "fixture.json")
            write_session(archive, root, ".", (CASE,))
            command = f"python -m fusionscope.cc2027.differential_screen . --case {CASE}"
        archive.writestr("README.md", "From this extraction directory, run with Python 3.12 or newer:\n\n"
                         f"    {command} > actual.json\n    cmp summary.json actual.json\n\n"
                         "The replay uses archived timing records, compiler outputs and traces. "
                         "Wall-time measurements are read from the stage timers.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("walltime", "efficientnet"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.kind == "efficientnet" and args.fixture is None:
        parser.error("efficientnet requires --fixture")
    package(args.kind, args.root, args.output, args.fixture)
