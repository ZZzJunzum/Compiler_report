"""Benchmark provenance and verification pipeline, with counted units.

Counts match paper inventory and replayed public-npbench-{small,extended-intel,
medium-intel}.json. 53 S presets are an Intel census; only the original 16 S
have both CPU hosts. Four M configurations are sizes of existing algorithms.
No diagram area encodes sample size or performance; nodes are schematic.
"""
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

from style import BLUE, GRAY, INK, apply, save


def box(axis, x, y, width, height, title, detail, color):
    axis.add_patch(FancyBboxPatch((x, y), width, height,
        boxstyle='round,pad=0.015,rounding_size=0.02',
        facecolor=color, edgecolor=INK, linewidth=.8))
    axis.text(x + width/2, y + height*.70, title, ha='center', va='center',
              fontsize=7.6, fontweight='bold', color=INK)
    axis.text(x + width/2, y + height*.29, detail, ha='center', va='center',
              fontsize=7, color=INK, linespacing=1.3)


def main():
    apply()
    fig, axis = plt.subplots(figsize=(7.0, 1.42))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.02)
    axis.set_xlim(0, 7)
    axis.set_ylim(0, 1.42)
    axis.axis('off')
    width, height = 1.58, .46
    sources = [
        ('Controlled reductions', '12 configurations\nprimary work × auxiliary work'),
        ('Complete model requests', '19 configurations / 7 models\nresident pretrained parameters'),
        ('Selection boundaries', '18 graphs\nexclusive, shared, ambiguous, tuple'),
        ('Public NPBench', '53 S presets + 4 M sizes\nfull census / targeted scale tests'),
    ]
    starts = [.04, 1.82, 3.60, 5.38]
    for x, (title, detail) in zip(starts, sources):
        box(axis, x, .91, width, height, title, detail, '#e7edf6')
        axis.plot([x + width/2, x + width/2], [.89, .76], color=INK, linewidth=.7)
    axis.plot([starts[0]+width/2, starts[-1]+width/2], [.76, .76], color=INK, linewidth=.7)
    axis.annotate('', xy=(3.5, .60), xytext=(3.5, .76),
                  arrowprops={'arrowstyle': '-|>', 'color': INK, 'lw': .8})
    stages = [
        ('Freeze inputs', 'source / parameter hashes'),
        ('Compile & select', 'entry graph / task counts'),
        ('Intervene locally', 'one fusion / fixed module'),
        ('Check & measure', 'outputs / code / latency'),
        ('Replay & report', 'effects / refusals / failures'),
    ]
    w, gap = 1.22, .18
    for i, (title, detail) in enumerate(stages):
        x = .04 + i*(w+gap)
        box(axis, x, .15, w, .43, title, detail,
            '#f5eee4' if i == 2 else '#f1f1f1')
        if i < 4:
            axis.annotate('', xy=(x+w+gap-.025,.37), xytext=(x+w+.025,.37),
                          arrowprops={'arrowstyle':'-|>', 'color':INK, 'lw':.8})
    axis.text(3.5, .015, 'Host, affinity, process and cap repetitions are measurement axes, not new workloads.',
              ha='center', va='bottom', fontsize=7)
    save(fig, 'benchmark')


if __name__ == '__main__':
    main()
