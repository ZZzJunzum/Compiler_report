"""Teaser from verified four-core localization and source-rewrite cohorts.

Sources: results/cc2027/partition/{school,company}-localize.json,
classifier-layout.json. MaxAbs-large-heavy: five process-paired differences
per CPU. ShuffleNetV2 counts: five independent process-paired savings per CPU.
Whiskers are extrema, not confidence intervals. These are distinct experiments.
"""
import json
from statistics import median

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from style import BLUE, GRAY, RED, INK, GRID, RESULTS, apply, save


def main():
    apply()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.7))
    fig.subplots_adjust(left=.071, right=.987, top=.70, bottom=.25, wspace=.35)
    axis, rewrite = axes
    labels = ('AMD', 'Intel')
    positions = np.arange(2)
    controls = []
    for name in ('school', 'company'):
        controls.append(json.loads((RESULTS / f'{name}-localize.json').read_text())['maxabs-large-heavy'])
    for offset, target, color, label in ((-.17, 'wrapped_reduce-window', BLUE, 'Window cap'),
                                         (.17, 'pass-off', RED, 'Whole pass')):
        records = [r['effects'][target] for r in controls]
        values = [r['ns'] / 1e6 for r in records]
        low = [v - min(r['paired_ns']) / 1e6 for v, r in zip(values, records)]
        high = [max(r['paired_ns']) / 1e6 - v for v, r in zip(values, records)]
        axis.bar(positions + offset, values, width=.28, color=color, edgecolor=INK,
                 linewidth=.6, yerr=[low, high], capsize=2,
                 error_kw={'linewidth': .7})
        for x, value, upper in zip(positions + offset, values, high):
            axis.text(x, value + upper + .10, f'{value:.2f}', ha='center', va='bottom',
                      fontsize=6.6, fontweight='bold', color='#a8322d')
    axis.set_ylim(0, 5.2)
    axis.set_yticks([0, 2, 4])
    axis.set_ylabel('Request slowdown (ms)')
    axis.set_title(r'$\mathbf{(a)}$ Locate an assignment-sensitive stage', pad=6)
    axis.text(.5, -.36, 'Nominal terminal reduction: already one task',
              transform=axis.transAxes, ha='center', fontsize=7)

    data = json.loads((RESULTS / 'classifier-layout.json').read_text())
    values = [median(data[host]['paired_savings_ns']) / 1e6 for host in ('amd', 'intel')]
    low = [value - min(data[host]['paired_savings_ns']) / 1e6
           for value, host in zip(values, ('amd', 'intel'))]
    high = [max(data[host]['paired_savings_ns']) / 1e6 - value
            for value, host in zip(values, ('amd', 'intel'))]
    rewrite.bar(positions, values, width=.28, color=BLUE, edgecolor=INK,
                linewidth=.6, yerr=[low, high], capsize=2, error_kw={'linewidth': .7})
    for x, value, upper in zip(positions, values, high):
        rewrite.text(x, value + upper + .08, f'{value:.2f}', ha='center', va='bottom',
                     fontsize=6.6, fontweight='bold', color='#a8322d')
    rewrite.set_ylim(0, 2.6)
    rewrite.set_yticks([0, 1, 2])
    rewrite.set_ylabel('Request saving (ms)')
    rewrite.set_title(r'$\mathbf{(b)}$ Validate a source-level rewrite', pad=6)
    rewrite.text(.5, -.36, 'ShuffleNet: prepack the classifier weight',
                 transform=rewrite.transAxes, ha='center', fontsize=7)
    for a in axes:
        a.set_xticks(positions, labels)
        a.set_xlim(-.55, 1.55)
        a.tick_params(axis='x', length=0)
        a.grid(axis='y', color=GRID, linewidth=.6, linestyle=(0, (1, 2)))
    legend = fig.legend(handles=[Patch(facecolor=BLUE, edgecolor=INK, label='Window cap (a)'),
                                 Patch(facecolor=RED, edgecolor=INK, label='Whole-pass toggle (a)')],
                        loc='upper center', bbox_to_anchor=(.28, .99), ncol=2,
                        fontsize=7, frameon=True, fancybox=True, shadow=True, edgecolor=INK)
    legend.get_frame().set_linewidth(.9)
    save(fig, 'teaser')


if __name__ == '__main__':
    main()
