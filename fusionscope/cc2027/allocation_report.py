"""Summarize archived XLA allocation and entry-copy evidence for the four traced cases."""
import argparse
import json
from pathlib import Path
import re

from fusionscope.cc2027.partition_probe import MODES
from fusionscope.hlo import Module
from fusionscope.ispass2027.compiler_audit import artifact_sets


def report(synthetic, models):
    output = {}
    cases = ((synthetic / "audit/four", "maxabs-large-heavy"),
             (models / "audit", "bert-attention-s16"),
             (models / "audit", "bert-attention-s128"),
             (models / "audit", "resnet18-b1"))
    for folder, name in cases:
        case = folder / name
        output[name] = {}
        measurement = json.loads((case / "run.json").read_text())
        for mode in MODES:
            hlo = Module((case / f"{mode}.hlo").read_text())
            files = artifact_sets(case / "compiler" / mode)
            report_path, = (path for key, path in files.items() if key.endswith("buffer-assignment.txt"))
            assignment = report_path.read_text()
            total = int(re.search(r"^Total bytes used: (\d+)", assignment, re.MULTILINE)[1])
            temp = sum(map(int, re.findall(r"^allocation \d+: size (\d+), preallocated-temp:",
                                           assignment, re.MULTILINE)))
            if temp != measurement["planned_temp_bytes"][mode]:
                raise ValueError(f"Temporary allocation disagrees with executable analysis in {name}/{mode}")
            output[name][mode] = {"total_bytes": total, "temp_bytes": temp,
                                  "entry_copies": [op.name for op in hlo.comps[hlo.entry] if op.kind == "copy"]}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.synthetic, args.models), indent=2))
