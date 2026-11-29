"""Partial-cap trends from task-curve-{amd,intel}.json.

Two existing controlled workloads, five paired timing processes per host.
Whiskers show all process differences, not confidence intervals. Plot only
caps <= the native task proposal; the appendix retains every audited cell.
"""
import json
from matplotlib import pyplot as plt
import style


def main():
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.75))
    fig.subplots_adjust(left=.14, right=.99, top=.70, bottom=.29, wspace=.68)
    handles = []
    for axis, case_name, title, caps, ticks in zip(
        axes, ('maxabs-large-heavy', 'moments-large-heavy'),
        ('(a) MaxAbs', '(b) Moments'),
        (('cap1', 'cap2', 'native'), ('cap1', 'cap2', 'cap4', 'native')),
        ([1, 2, 3], [1, 2, 4, 8]), strict=True,
    ):
        for host, color, marker in (('amd', style.BLUE, 'o'), ('intel', style.RED, 's')):
            data = json.loads((style.RESULTS / f'task-curve-{host}.json').read_text())[case_name]
            rows = [data['modes'][cap] for cap in caps]
            assert all(len(row['paired_ns']) == 5 for row in rows)
            assert all(row['tasks'] <= data['modes']['native']['tasks'] for row in rows)
            values = [row['delta_ns'] / 1e6 for row in rows]
            low = [v-min(r['paired_ns'])/1e6 for v,r in zip(values,rows)]
            high = [max(r['paired_ns'])/1e6-v for v,r in zip(values,rows)]
            line = axis.errorbar([row['tasks'] for row in rows], values,
                                yerr=[low,high], color=color, marker=marker,
                                markerfacecolor='white', markeredgewidth=.8,
                                markersize=3.6, linewidth=1, capsize=2,
                                label='AMD' if host=='amd' else 'Intel')
            if axis is axes[0]:handles.append(line)
        axis.set_xticks(ticks)
        axis.set_title(title, pad=4)
        axis.set_ylabel('Slowdown (ms)')
        axis.grid(color=style.GRID, linewidth=.6, linestyle=(0,(1,2)))
        axis.axhline(0,color=style.INK,linewidth=.6)
    fig.supxlabel('Tasks in the capped fusion', y=.04, fontsize=7.6, fontweight='bold')
    style.legend(fig, handles, 2)
    style.save(fig, 'partial-caps')


if __name__ == '__main__':
    main()
