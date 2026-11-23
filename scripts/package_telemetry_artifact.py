"""Package the monitoring replay code and anonymized timing records."""
import argparse
import io
import json
from pathlib import Path
import re
import tarfile

CODE = (
    "fusionscope/__init__.py",
    "fusionscope/ispass2027/__init__.py",
    "fusionscope/ispass2027/grouped_counts.py",
    "fusionscope/ispass2027/telemetry.py",
    "fusionscope/ispass2027/telemetry_benchmark.py",
    "scripts/export_telemetry.py",
    "docs/experiments/ispass2027-telemetry-replay.md",
)


def add(archive, name, data):
    info = tarfile.TarInfo(f"inference-monitoring/{name}")
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def package(output, repository, cohorts):
    with output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name in CODE:
            add(archive, name, (repository / name).read_bytes())
        for path in sorted((repository / "results/ispass2027/telemetry").glob("*.json")):
            add(archive, f"results/ispass2027/telemetry/{path.name}", path.read_bytes())
        for index, root in enumerate(cohorts, 1):
            records = sorted(root.glob("*/*/run.json"))
            if not (root / "finished.txt").is_file() or len(records) != 6:
                raise ValueError(f"Incomplete telemetry cohort: {root}")
            for path in records:
                record = json.loads(path.read_text())
                record["host"] = f"host-{index}"
                add(archive, f"raw/panel-{index}/{path.relative_to(root)}",
                    (json.dumps(record) + "\n").encode())
            for path in sorted(root.glob("*/p0/*.hlo")):
                hlo = re.sub(r'"[^"\n]*/fusionscope/', '"fusionscope/', path.read_text())
                add(archive, f"raw/panel-{index}/{path.relative_to(root)}", hlo.encode())
            add(archive, f"raw/panel-{index}/summary.json", (root / "summary.json").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cohorts", type=Path, nargs="+")
    arguments = parser.parse_args()
    package(arguments.output, Path(__file__).resolve().parents[1], arguments.cohorts)
