"""Draw images/error_by_horizon.png from results/benchmark.csv."""
import pathlib

import matplotlib
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {'Last value': '#257de0', 'Same time last week': '#b0246e', 'Hour-of-week average': '#f47230', 'Hour-of-week median': '#8a5a00',
          'Linear model': '#00b894', 'Gradient boosting, absolute loss': '#6a4ce2'}
NUDGE = {   # labels that would overlap
  'metr-la': {'Same time last week': 4, 'Last value': -4, 'Hour-of-week average': 7, 'Linear model': 3, 'Hour-of-week median': -5, 'Gradient boosting, absolute loss': -6},
  'pems-bay': {'Last value': 9, 'Same time last week': 7, 'Hour-of-week average': 0, 'Hour-of-week median': -5, 'Linear model': -5},
}
INK, MUTED, GRID = '#191919', '#666666', '#e7e7e7'
TITLES = {'metr-la': 'METR-LA: Los Angeles, 2012', 'pems-bay': 'PEMS-BAY: San Francisco Bay Area, 2017'}


def main():
  table = pd.read_csv('results/benchmark.csv')
  plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 12})
  figure, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True, dpi=120)
  for axis, (dataset, title) in zip(axes, TITLES.items(), strict=True):
    for model, color in COLORS.items():
      line = table[(table.dataset == dataset) & (table.model == model)]
      axis.plot(line.minutes, line.mae, color=color, linewidth=2, marker='o', markersize=8, markeredgecolor='white', markeredgewidth=2, label=model.replace(', absolute loss', ''))
      axis.annotate(f'{line.mae.iloc[-1]:.2f}', (60, line.mae.iloc[-1]), xytext=(9, NUDGE[dataset].get(model, 0)), textcoords='offset points',
                    va='center', color=INK, fontsize=11)
    axis.set_title(title, loc='left', color=INK, fontsize=13)
    axis.set_xticks([15, 30, 60], ['15 minutes', '30 minutes', '60 minutes'])
    axis.set_xlim(11, 67)
    axis.set_ylim(0, 6)
    axis.grid(axis='y', color=GRID, linewidth=0.8)
    axis.tick_params(colors=MUTED, length=0)
    axis.spines[['top', 'right', 'left']].set_visible(False)
    axis.spines['bottom'].set_color('#c2c2c2')
  axes[0].set_ylabel('Mean absolute error (mph)', color=MUTED)
  figure.suptitle('Forecast error of simple baselines, by how far ahead they look', x=0.041, ha='left', fontsize=16, fontweight='bold', color=INK)
  figure.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=6, frameon=False, labelcolor=MUTED)
  figure.tight_layout(rect=(0, 0.07, 1, 0.98))
  pathlib.Path('images').mkdir(exist_ok=True)
  figure.savefig('images/error_by_horizon.png')


if __name__ == '__main__':
  main()
