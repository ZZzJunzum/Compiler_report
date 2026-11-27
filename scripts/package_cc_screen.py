"""Package the fresh diagnostic screen panel and its offline replay."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_expansion import write_session
from package_cc_partition import CODE, write_evidence
from fusionscope.cc2027.differential_screen import CONFIRM_CASES, HOSTS
from fusionscope.cc2027.diagnostic_budget import SCREEN_REQUESTS


def package(root, output, report, retrospective, confirmation, manifest):
    repo = Path(__file__).resolve().parents[1]
    availability = json.loads(manifest.read_text())
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for filename in (*CODE, "fusionscope/cc2027/differential_screen.py",
                         "scripts/run_cc_screen_panel.sh", "scripts/run_cc_screen_confirmation.sh"):
            write_evidence(archive, repo / filename, filename)
        for host in HOSTS:
            fresh_cases = availability["fresh"][host]
            if not set(fresh_cases) <= set(SCREEN_REQUESTS):
                raise ValueError(f"Unknown fresh cases for {host}")
            for case in fresh_cases:
                folder = root / host
                if not (folder / f"{case}-summary.json").is_file():
                    raise ValueError(f"Missing completed run for {host}/{case}")
                for lane in ("native", "pass-off"):
                    trace, = (folder / "profile" / case / lane).rglob("perfetto_trace.json.gz")
                    if not trace.stat().st_size:
                        raise ValueError(f"Empty profiler capture for {host}/{case}/{lane}")
            if fresh_cases:
                write_session(archive, root / host, host, fresh_cases)
            followup = f"{host}-confirmation"
            folder = root / followup
            confirm_cases = availability["confirmation"][host]
            if not set(confirm_cases) <= set(CONFIRM_CASES):
                raise ValueError(f"Unknown confirmation cases for {host}")
            for case in confirm_cases:
                if not (folder / f"{case}-summary.json").is_file():
                    raise ValueError(f"Missing confirmation for {host}/{case}")
                for lane in ("native", "pass-off"):
                    trace, = (folder / "profile" / case / lane).rglob("perfetto_trace.json.gz")
                    if not trace.stat().st_size:
                        raise ValueError(f"Empty profiler capture for {followup}/{case}/{lane}")
                path = Path("profile") / case / "proposed.json"
                write_evidence(archive, folder / path, str(Path(followup) / path))
            if confirm_cases:
                write_session(archive, folder, followup, confirm_cases)
        write_evidence(archive, manifest, "availability.json")
        write_evidence(archive, confirmation, "confirmation.json")
        write_evidence(archive, report, "fresh.json")
        write_evidence(archive, retrospective, "retrospective.json")
        archive.writestr("README.md", """# Differential profiling
The archive contains the sweeps and profiler traces listed in availability.json. Recompute
fresh.json with the following command from the extraction directory.

    python -m fusionscope.cc2027.differential_screen . --panel fresh --availability availability.json

To recompute retrospective.json, extract the accompanying earlier benchmark
archive in a different directory and pass that directory as the root.

    python -m fusionscope.cc2027.differential_screen path-to-earlier-archive --panel retrospective

Replay the fresh recommendations and the corresponding short confirmation.

    python -m fusionscope.cc2027.differential_screen . --panel confirmation --availability availability.json

The ranked prefixes count whole-pass disabling as one comparison build.
The script reproduces the LLVM audits and native and pass-off timing spans.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("retrospective", type=Path)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    package(args.root, args.output, args.report, args.retrospective, args.confirmation, args.manifest)
