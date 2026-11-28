"""Build one anonymous replay archive for the CC ranking replication."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_expansion import write_session
from package_cc_partition import CODE, write_evidence

REQUESTS = ("mobilenetv2", "squeezenet11-logits", "shufflenetv2-x05-logits")
EXTRA_CODE = (
    "fusionscope/cc2027/differential_screen.py",
    "scripts/run_cc_screen_replication.sh",
)


def package(root, output):
    repo = Path(__file__).resolve().parents[1]
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name in (*CODE, *EXTRA_CODE):
            write_evidence(archive, repo / name, name)
        for request in REQUESTS:
            name = f"{request}-report.json"
            write_evidence(archive, root / name, name)
        write_session(archive, root, ".", REQUESTS)
        archive.writestr("README.md", """# CC ranking replication
Use Python 3.12 or newer. From the extraction directory, run:

    for case in mobilenetv2 squeezenet11-logits shufflenetv2-x05-logits; do
        python -m fusionscope.cc2027.differential_screen . --case "$case" > "actual-$case.json"
        cmp "$case-report.json" "actual-$case.json" || exit 1
    done

Each report checks five timing records, candidate order, output validation
records, generated code, and both profiles. The archive replays measurements
without requiring model weights or an XLA build.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.root, args.output)
