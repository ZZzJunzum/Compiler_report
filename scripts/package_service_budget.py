"""Package anonymized service timings and code used to replay the submission tables."""
import argparse
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile


CODE = (
    "fusionscope/__init__.py",
    "fusionscope/ispass2027/__init__.py",
    "fusionscope/ispass2027/service_budget.py",
    "fusionscope/ispass2027/paced_service.py",
    "fusionscope/ispass2027/cuda_accounting.py",
    "fusionscope/ispass2027/shift_check.py",
    "fusionscope/ispass2027/cross_backend.py",
    "fusionscope/ispass2027/telemetry.py",
    "fusionscope/ispass2027/request.py",
    "fusionscope/ispass2027/grouped_counts.py",
    "fusionscope/ispass2027/bert_block.py",
    "fusionscope/ispass2027/narrow_counts.py",
    "fusionscope/cpu_cost/workloads.py",
    "fusionscope/partition/workloads.py",
    "paper/ispass_service_rows.py",
)
PRIVATE = re.compile(rb"fangerqi|/mnt/ssd|/mnt/data2|gpu003|CVLL|/Users/mac|ZZzJunzum|timzyfang",
                     re.IGNORECASE)


def write(archive, path, name):
    data = path.read_bytes()
    if PRIVATE.search(data):
        raise ValueError(f"Host-specific text in {path.name}")
    archive.writestr(name, data)


def package(output, hosts, paced=()):
    repo = Path(__file__).resolve().parents[1]
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name in CODE:
            write(archive, repo / name, name)
        for name, root in hosts.items():
            timing = sorted(root.glob("*/p*/run.json"))
            if not (root / "finished.txt").is_file() or len(timing) != 6:
                raise ValueError(f"Expected a complete cohort for {name}")
            for record in timing:
                write(archive, record, f"raw/{name}/{record.relative_to(root)}")
            write(archive, root / "summary.json", f"service-{name}.json")
        for name, root in paced:
            timing = [path for path in sorted(root.glob("*.json")) if path.name != "summary.json"]
            if not (root / "finished.txt").is_file() or len(timing) != 6:
                raise ValueError(f"Expected a complete paced cohort for {name}")
            for record in timing:
                write(archive, record, f"paced/{name}/{record.name}")
            write(archive, root / "summary.json", f"paced-{name}.json")
        for label in ("bert-cuda-accounting", "shift-squeezenet11", "shift-mobilenetv2"):
            write(archive, repo / f"results/ispass2027/telemetry/{label}.json", f"{label}.json")
        archive.writestr("README.md", """# Activation monitoring budget replay

In an environment with Python 3.12, NumPy and JAX CPU installed, run:

    python -m fusionscope.ispass2027.service_budget --out raw/amd --summarize 3 > replay-amd.json
    python -m fusionscope.ispass2027.service_budget --out raw/intel --summarize 3 > replay-intel.json
    python paper/ispass_service_rows.py service-amd.json service-intel.json

When the paced cohorts are bundled, regenerate them with:

    python -m fusionscope.ispass2027.paced_service --out paced/amd --summarize
    python -m fusionscope.ispass2027.paced_service --out paced/intel --summarize

The replay arguments, timing data, input fixture digests and saved summaries
allow independent reconstruction of the CPU budget results. The fixed periodic
arrivals are applied offline to each sequence of measured service times.

The CUDA accounting summary and exposure comparison summaries are included.
The source scripts can rerun their calculations from a compatible Nsight
Systems SQLite export and the original model fixture, respectively. Model
weights and source photos are distributed by their original providers.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("amd", type=Path)
    parser.add_argument("intel", type=Path)
    parser.add_argument("--paced", type=Path, nargs=2, metavar=("AMD", "INTEL"), default=[])
    args = parser.parse_args()
    package(args.output, {"amd": args.amd, "intel": args.intel}, zip(("amd", "intel"), args.paced))
