"""Plot conventions adapted from the supplied paper-figure-style guide."""
from pathlib import Path

import matplotlib as mpl
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results/cc2027/partition"
BLUE, GRAY, RED = "#5b8bd0", "#cbcbcb", "#cf6a5f"
INK, GRID = "#262626", "#cdbfc4"


def apply():
    plt.switch_backend("Agg")
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 7.6,
        "axes.labelweight": "bold", "axes.titlesize": 8, "axes.linewidth": 0.9,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.axisbelow": True, "pdf.fonttype": 42,
    })


def frame(axis, letter, title, grid="both"):
    axis.set_title(rf"$\mathbf{{({letter})}}$ {title}")
    axis.grid(axis=grid, color=GRID, linewidth=0.6, linestyle=(0, (1, 2)))


def legend(figure, handles, columns):
    frame = figure.legend(handles=handles, loc="upper center", ncol=columns,
                          frameon=True, fancybox=True, shadow=True, framealpha=1,
                          edgecolor="black", fontsize=7, borderpad=0.35)
    frame.get_frame().set_linewidth(0.9)


def save(figure, name):
    figure.savefig(HERE / f"{name}.pdf", metadata={"Author": None})
    preview = HERE.parents[1] / ".scratch/cc-figures"
    preview.mkdir(parents=True, exist_ok=True)
    figure.savefig(preview / f"{name}.png", dpi=240)
