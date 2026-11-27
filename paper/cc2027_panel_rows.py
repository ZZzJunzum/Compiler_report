"""Render every four-core reduction cell from the verified host summaries."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/cc2027/partition"
hosts = [json.loads((ROOT / f"{name}-audit.json").read_text())["cells"]["four"] for name in ("school", "company")]
for family, label in (("moments", "Moments"), ("maxabs", "MaxAbs")):
    for size in ("small", "medium", "large"):
        for readout in ("light", "heavy"):
            workload = f"{family}-{size}-{readout}"
            row = [label if size == "small" and readout == "light" else "",
                   size.capitalize() if readout == "light" else "", readout.capitalize()]
            for host in hosts:
                cell = host[workload]
                timings = cell["latency"]
                row.extend(f"{n / 1e3:.2f}" for n in (
                    timings["target-off_minus_native"], timings["pass-off_minus_native"], cell["floor_ns"]
                ))
            print(" & ".join(row) + r"\\")
    if family == "moments":
        print(r"\midrule")
