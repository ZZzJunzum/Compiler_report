"""Render the fixed service-budget scenarios from complete cohort summaries."""
import argparse
import json
from pathlib import Path

LABELS = {"squeezenet11": "SqueezeNet", "bert-attention-s64": "BERT attention"}
MODES = ("S", "J", "C")
RATES = ("1%", "10%", "100%")


def rows(path, device):
    data = json.loads(path.read_text())
    for case, label in LABELS.items():
        cohort = data[case]
        lanes = cohort["lanes"]
        processes = cohort["processes"]
        if processes != 3:
            raise ValueError(f"Expected three complete runs in {path}/{case}")
        yield f"{device} / {label} & -- & {lanes['V0']['response_p95_ns']/1e6:.2f} & -- & " \
              f"{lanes['V0']['capacity_rps']:.0f} & {lanes['V0']['budget_met_runs']}/{processes} \\\\"
        for rate in RATES:
            row = lanes[f"J/{rate}"]
            yield f" & {rate[:-1]}\\% & {row['response_p95_ns']/1e6:.2f} & " \
                  f"{row['response_sampled_p95_ns']/1e6:.2f} & {row['capacity_rps']:.0f} & " \
                  f"{row['budget_met_runs']}/{processes} \\\\"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.input:
        label = {"amd": "AMD", "intel": "Intel", "5090": "RTX 5090"}[path.stem.rsplit("-", 1)[-1]]
        print("\n".join(rows(path, label)))
