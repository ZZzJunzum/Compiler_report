"""MaxAbs partial caps from task-curve-{amd,intel}.json, five processes per host.

Points are paired process medians relative to native. Whiskers show the range
of individual process differences. Native is zero by construction.
"""
import json

from matplotlib import pyplot as plt

import style


def main():
    style.apply()
    figure, axis = plt.subplots(figsize=(3.33, 1.92))
    figure.subplots_adjust(left=.15, bottom=.23, right=.97, top=.72)
    handles = []
    for host, color, marker, filled in (("amd", style.BLUE, "o", True),
                                        ("intel", style.RED, "s", False)):
        case = json.loads((style.RESULTS / f"task-curve-{host}.json").read_text())["maxabs-large-heavy"]
        for cap in ("cap1", "cap2", "native"):
            row = case["modes"][cap]
            value = row["delta_ns"] / 1e6
            differences = [point / 1e6 for point in row["paired_ns"]]
            axis.errorbar(row["tasks"], value,
                          yerr=[[value - min(differences)], [max(differences) - value]],
                          fmt="none", ecolor=color, capsize=2, linewidth=.8)
        rows = [case["modes"][cap] for cap in ("cap1", "cap2", "native")]
        line, = axis.plot([row["tasks"] for row in rows], [row["delta_ns"] / 1e6 for row in rows],
                          color=color, marker=marker, markersize=3.8, markeredgewidth=.8,
                          markerfacecolor=color if filled else "white", label=host.upper() if filled else "Intel",
                          linewidth=1.4 if filled else 1, linestyle="-" if filled else "--")
        handles.append(line)
    axis.set(xticks=[1, 2, 3], xlim=(.84, 3.16), xlabel="Tasks in the window reduction",
             ylabel="Paired slowdown (ms)")
    style.frame(axis, "a", "Large MaxAbs on eight allowed cores")
    style.legend(figure, handles, 2)
    style.save(figure, "maxabs-task-curve")


if __name__ == "__main__":
    main()
