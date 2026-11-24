"""Package the anonymous CC partition measurements and compiler evidence."""
import argparse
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
    "patches/xla/fusion-partition-cap.patch",
    "scripts/check_cc_target_selection.py",
)
EXACT_SUFFIXES = (".o", "ir-with-opt.ll", "buffer-assignment.txt", "memory-usage-report.txt")
IDENTIFIERS = re.compile(rb"fangerqi|/mnt/ssd|/mnt/data2|gpu003|CVLL|/Users/mac|ZZzJunzum|timzyfang",
                         re.IGNORECASE)
HLO_PREFIX = re.compile(rb'"[^"\n]*/fusionscope/')


def package(raw, output):
    worktree = Path(__file__).resolve().parents[1]
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name in CODE:
            archive.writestr(name, (worktree / name).read_bytes())
        for label, hostname in (("amd", "school"), ("intel", "company")):
            for phase, suffix in (("panel", "v1"), ("localization", "localize")):
                folder = raw / f"cc-20261124-{hostname}-{suffix}"
                if not (folder / "finished.txt").is_file():
                    raise ValueError(f"Incomplete experiment: {folder}")
                for path in sorted(folder.rglob("*")):
                    if not path.is_file():
                        continue
                    if not (path.name.endswith(EXACT_SUFFIXES) or path.suffix in (".hlo", ".json")
                            or path.name == "input.mlir"):
                        continue
                    data = path.read_bytes()
                    if path.suffix == ".hlo":
                        data = HLO_PREFIX.sub(b'"fusionscope/', data)
                    if IDENTIFIERS.search(data):
                        raise ValueError(f"Found a host identifier in {path}")
                    archive.writestr(f"{label}/{phase}/{path.relative_to(folder)}", data)
        archive.writestr("README.md", """# Scoped XLA CPU task assignment
Python 3.12 or newer can recompute the reports from the recorded timings and byte-exact LLVM and object files.

    python -m fusionscope.cc2027.partition_report amd/panel amd/localization
    python -m fusionscope.cc2027.partition_report intel/panel intel/localization

The drivers compile with JAX 0.9.0.1 and jaxlib built at XLA
bb760b047bdbfeff962f0366ad5cc782c98657e0 with the bundled cap patch.
The benchmark generates its own NumPy 2.3.5 inputs. On Linux, set
JAX_PLATFORMS=cpu and use taskset to select physical cores. The driver help
includes individual timing, audit and cohort summary commands.

The replay includes scheduled HLO with repository-relative source paths
and complete code and timing evidence for the synthetic panel. The three
formal conditions use identical input programs. Host environment files are
omitted from this review archive.
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.raw, args.output)


if __name__ == "__main__":
    main()
