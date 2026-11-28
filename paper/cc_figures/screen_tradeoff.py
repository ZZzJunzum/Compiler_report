"""Budget tradeoff from screen-{fresh,retrospective}.json.

Each point is the median observed build plus capture/export cost and mean
recovery among scoreable cohorts. Point labels are comparison build budgets.
"""
import json

from matplotlib import pyplot as plt

import style


def main():
    style.apply()
    figure, axes = plt.subplots(1, 2, figsize=(7, 2.22), sharex=True, sharey=True)
    figure.subplots_adjust(left=.075, bottom=.22, right=.985, top=.74, wspace=.14)
    handles = []
    for axis, (panel, title, letter) in zip(axes, (("fresh", "Frozen panel", "a"),
                                                    ("retrospective", "Earlier cohorts", "b"))):
        aggregate = json.loads((style.RESULTS / f"screen-{panel}.json").read_text())["aggregate"]
        for method, label, color, marker, filled in (
            ("native-profile", "Native profile", "#666666", "s", False),
            ("differential", "Differential profile", style.BLUE, "o", True),
        ):
            budgets = ("2", "3", "5")
            points = [aggregate[method][budget] for budget in budgets]
            x = [point["median_cost_ms"] / 1e3 for point in points]
            y = [point["mean_recovered"] * 100 for point in points]
            line, = axis.plot(x, y, color=color, marker=marker, markersize=3.8,
                              markerfacecolor=color if filled else "white", markeredgewidth=.8,
                              linewidth=1.4 if filled else 1, label=label,
                              linestyle="-" if filled else "--")
            for xx, yy, budget in zip(x, y, budgets):
                axis.annotate(budget, (xx, yy), xytext=(4, 4 if filled else -8),
                              textcoords="offset points", fontsize=7, color=color)
            if panel == "fresh":
                handles.append(line)
        axis.set(xlabel="Median measured cost (s)", ylim=(0, 109), xlim=(0, 3.8),
                 yticks=(0, 25, 50, 75, 100))
        style.frame(axis, letter, title)
    axes[0].set_ylabel("Mean recovery (%)")
    style.legend(figure, handles, 2)
    style.save(figure, "screen-tradeoff")


if __name__ == "__main__":
    main()
