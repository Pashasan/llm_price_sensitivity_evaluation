"""
Compare parametric (log-price, linear price) vs non-parametric (decile dummy)
price response curves.

For each LLM, the non-parametric decile coefficients trace the actual shape of
the price-utility mapping.  The parametric models imply a specific curve:
  Log-price :  beta_log   * [ln(median_k) - ln(median_D1)]
  Linear    :  beta_lin   * [median_k     - median_D1]

Plotting all three on the same axes reveals which functional form better
captures the non-parametric pattern.

Saves: parametric_vs_nonparametric.png
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from config import (MODELS, N_DECILES, build_dataset,
                    compute_decile_edges, decile_medians, decile_tick_labels)

OUTPUT_FILE = 'parametric_vs_nonparametric.png'

# -- Setup ---------------------------------------------------------------------
edges = compute_decile_edges()
medians = decile_medians(edges)
deciles = np.arange(1, N_DECILES + 1)
xtick_labels = decile_tick_labels(edges)

n_models = len(MODELS)
fig, axes = plt.subplots(1, n_models, figsize=(4.5 * n_models, 5.5), sharey=True)
if n_models == 1:
    axes = [axes]

for ax, model_name in zip(axes, MODELS):
    df = build_dataset(model_name, decile_edges=edges)
    y = df['choice_A']

    # --- Non-parametric: decile dummies ---
    decile_vars = [f'dd_D{i}' for i in range(2, N_DECILES + 1)]
    X_np = sm.add_constant(df[['d_stars', 'd_sqft_100', 'd_bed'] + decile_vars])
    m_np = sm.Logit(y, X_np).fit(disp=False)

    np_coef = np.zeros(N_DECILES)
    np_se = np.zeros(N_DECILES)
    for i in range(2, N_DECILES + 1):
        np_coef[i - 1] = m_np.params[f'dd_D{i}']
        np_se[i - 1] = m_np.bse[f'dd_D{i}']

    # --- Log-price model ---
    X_log = sm.add_constant(df[['d_stars', 'd_sqft_100', 'd_bed', 'd_log_price']])
    m_log = sm.Logit(y, X_log).fit(disp=False)
    beta_log = m_log.params['d_log_price']
    implied_log = beta_log * (np.log(medians) - np.log(medians[0]))

    # --- Linear price model ---
    X_lin = sm.add_constant(df[['d_stars', 'd_sqft_100', 'd_bed', 'd_price']])
    m_lin = sm.Logit(y, X_lin).fit(disp=False)
    beta_lin = m_lin.params['d_price']
    implied_lin = beta_lin * (medians - medians[0])

    # --- Plot ---
    ax.fill_between(deciles, np_coef - np_se, np_coef + np_se,
                    alpha=0.2, color='#333333', zorder=2)
    ax.plot(deciles, np_coef, 'o-', color='#333333', linewidth=1.5,
            markersize=5, label='Non-parametric', zorder=3)
    ax.plot(deciles, implied_log, 's--', color='#1f77b4', linewidth=1.5,
            markersize=4, label='ln(price)', zorder=3)
    ax.plot(deciles, implied_lin, '^:', color='#d62728', linewidth=1.5,
            markersize=4, label='Linear price', zorder=3)

    ax.axhline(0, color='grey', linewidth=0.5, linestyle='--', zorder=1)
    ax.set_title(model_name)
    ax.set_xlabel('Price decile')
    ax.set_xticks(deciles)
    ax.set_xticklabels(xtick_labels, fontsize=7, rotation=45, ha='right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

axes[0].set_ylabel('Utility (relative to D1)')
axes[-1].legend(frameon=False, fontsize=9)
fig.suptitle('Parametric vs non-parametric price response', fontsize=13, y=1.02)
fig.tight_layout()

fig.savefig(OUTPUT_FILE, dpi=200, bbox_inches='tight')
print(f'Plot saved to {OUTPUT_FILE}')
plt.show()
