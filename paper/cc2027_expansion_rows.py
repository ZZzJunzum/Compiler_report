"""Rebuild the scaling and request-transfer tables from verified summaries."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/cc2027/partition"
HOSTS = ("amd", "intel")
AFFINITIES = {"two": 2, "four": 4, "eight": 8}
REQUESTS = {
    "bert-ffn-s64": "BERT FFN 64",
    "bert-attention-s64": "BERT attention 64",
    "squeezenet11-b4": "SqueezeNet b4",
    "mobilenetv2-b4": "MobileNetV2 b4",
}


def read(host, experiment):
    return json.loads((ROOT / f"{experiment}-{host}.json").read_text())


def scaling():
    for host in HOSTS:
        summary = read(host, "scaling")
        for affinity, cores in AFFINITIES.items():
            rows = summary[affinity].values()
            local = sum(bool(row["functions_changed"]["target-off"]) for row in rows)
            measured = sum(row["collateral_resolved"] for row in rows)
            corroborated = sum(
                row["collateral_resolved"] and bool(set(row["functions_changed"]["pass-off"])
                                                    - set(row["functions_changed"]["target-off"]))
                for row in rows
            )
            reversals = sum(row["direction_reversal"] for row in rows)
            label = host.upper() if host == "amd" else "Intel"
            yield f"{label} & {cores} & {local} & {measured} & {corroborated} & {reversals}" + r" \\"


def transfer():
    for host in HOSTS:
        summary = read(host, "transfer-ranking")
        for case, row in summary.items():
            label = REQUESTS[case]
            best = row["best_effect_ns"]
            fields = [host.upper() if host == "amd" else "Intel", label, str(row["candidates"])]
            for method, pair in row["fractions"].items():
                if best is None:
                    fields.append("--")
                elif method == "target" and not row["prefix_build_ns"]["target"]["1"]:
                    fields.append("a")
                else:
                    fields.append(" / ".join(f"{pair[key]:.2g}" for key in ("1", "3")))
            fields.append("--" if best is None else f"{best / 1e6:.2f}")
            yield " & ".join(fields) + r" \\"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", choices=("scaling", "transfer"))
    args = parser.parse_args()
    print("\n".join(scaling() if args.table == "scaling" else transfer()))
