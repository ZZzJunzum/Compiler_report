"""Plot per-process tails relative to the preset request budgets."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/ispass2027/telemetry"
CASES = (("squeezenet11", "SqueezeNet, 20 ms budget"),
         ("bert-attention-s64", "BERT attention, 4 ms budget"))
POLICIES = (("V0", "V0", "Predict"), ("J/1%", "J/1", "1%"),
            ("J/10%", "J/10", "10%"), ("J/100%", "J/100", "100%"))

matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                            "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(7.05, 3.1), sharex=True, sharey=True)
for i, (host, label) in enumerate((("amd", "AMD"), ("intel", "Intel"))):
    replay = json.loads((RESULTS / f"service-{host}.json").read_text())
    paced = json.loads((RESULTS / f"paced-{host}.json").read_text())
    for j, (case, title) in enumerate(CASES):
        ax = axes[i][j]
        budget = replay[case]["budget_ms"] * 1e6
        ax.axhline(1, c="#555555", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(.18, 64)
        for k, (r, p, _) in enumerate(POLICIES):
            a = [row[r]["response_p95_ns"] / budget for row in replay[case]["per_process"]]
            b = [x / budget for x in paced[case]["lanes"][p]["per_process_response_p95_ns"]]
            for values, offset, color, marker, name in (
                (a, -.14, "#16669a", "o", "FIFO replay"),
                (b, .14, "#9d3d00", "s", "Paced execution"),
            ):
                ax.scatter([k + offset + dx for dx in (-.025, 0, .025)], values,
                           c=color, marker=marker, s=17, linewidth=0,
                           label=name if i == j == k == 0 else None)
        ax.grid(True, axis="y", alpha=.18)
        ax.set_title(f"{label} / {title}", fontsize=8.5)
        ax.set_xticks(range(len(POLICIES)), [item[2] for item in POLICIES])
        ax.set_yticks((.25, 1, 4, 16, 64), ("0.25", "1", "4", "16", "64"))
        if j == 0:
            ax.set_ylabel("p95 / budget")
fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
fig.subplots_adjust(left=.08, right=.985, top=.81, bottom=.09, wspace=.16, hspace=.34)
fig.savefig(ROOT / "paper/ispass-paced-budget.pdf", metadata={"CreationDate": None})
