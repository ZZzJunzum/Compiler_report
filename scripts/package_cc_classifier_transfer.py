"""Package the four new source-change cohorts and verify the offline replay."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from package_cc_partition import CODE, write_evidence
from fusionscope.cc2027.classifier_layout import report

CASES = ("shufflenetv2-x05-logits", "efficientnet-b0-logits")


def package(root, output):
    repo = Path(__file__).resolve().parents[1]
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name in (*CODE, "fusionscope/cc2027/classifier_layout.py",
                     "scripts/run_cc_classifier_transfer.sh"):
            write_evidence(archive, repo / name, name)
        for host in ("amd", "intel"):
            for case in CASES:
                folder = root / f"layout-{host}" / case
                expected = json.loads((folder / "summary.json").read_text())
                if report(folder) != expected:
                    raise ValueError(f"Replay differs for {host}/{case}")
                for path in sorted(folder.rglob("*")):
                    if path.is_file() and path.name in {"run.json", "summary.json", "native.hlo",
                                                        "native-repeat.hlo", "packed.hlo"}:
                        name = str(Path(host) / case / path.relative_to(folder))
                        write_evidence(archive, path, name)
        archive.writestr("README.md", """# Classifier layout transfer
The archive contains five shuffled-process measurements per host and request.
Recompute each summary using Python 3.12 or newer, from the extraction directory.

    for host in amd intel; do
        for case in shufflenetv2-x05-logits efficientnet-b0-logits; do
            python -m fusionscope.cc2027.classifier_layout "$host/$case" > actual.json
            cmp "$host/$case/summary.json" actual.json || exit 1
        done
    done

Original inputs and weights are identified by their fixture digest; reproducing
these offline comparisons does not require loading model parameters.
""")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    package(a.root, a.output)
