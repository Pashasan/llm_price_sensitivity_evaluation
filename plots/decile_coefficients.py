"""
Plot decile-specific price coefficients from the non-parametric logit model.
Reads nonparametric_decile_coefficients.csv produced by
estimation/nonparametric.py.

Each LLM gets its own line with +/- 1 SE shaded bands.
"""

import pandas as pd
import matplotlib.pyplot as plt

CSV_FILE = 'nonparametric_decile_coefficients.csv'
OUTPUT_FILE = 'decile_coefficients_plot.png'

df = pd.DataFrame(pd.read_csv(CSV_FILE))
models = df['model'].unique()

fig, ax = plt.subplots(figsize=(8, 5))

colors = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f']
markers = ['o', 's', '^', 'D', 'v', 'P', 'X', 'h']

for i, model_name in enumerate(models):
    sub = df[df['model'] == model_name].sort_values('decile')
    x = sub['decile'].values
    y = sub['coef'].values
    se = sub['se'].values

    ax.plot(x, y, marker=markers[i % len(markers)],
            color=colors[i % len(colors)], label=model_name,
            linewidth=1.5, markersize=5, zorder=3)
    ax.fill_between(x, y - se, y + se, alpha=0.15,
                    color=colors[i % len(colors)], zorder=2)

ax.axhline(0, color='grey', linewidth=0.5, linestyle='--', zorder=1)
ax.set_xlabel('Price decile')
ax.set_ylabel('Coefficient (relative to D1)')
ax.set_title('Non-parametric price response: decile dummy coefficients')
ax.set_xticks(range(1, 11))
ax.set_xticklabels([f'D{i}' for i in range(1, 11)])
ax.legend(frameon=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()

fig.savefig(OUTPUT_FILE, dpi=200)
print(f'Plot saved to {OUTPUT_FILE}')
plt.show()
