"""
Parametric vs non-parametric price response, split by room size.

Row 1: tasks where both options are small rooms (150-475 sqft)
Row 2: tasks where both options are large rooms (500-800 sqft)
Columns: one per LLM

Each subplot annotates the estimated ln(price) and linear price coefficients.

Saves: parametric_vs_nonparametric_by_room_size.png
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from config import (MODELS, N_DECILES, build_dataset,
                    compute_decile_edges, decile_medians,
                    decile_tick_labels, sig_stars)

OUTPUT_FILE = 'parametric_vs_nonparametric_by_room_size.png'
SQFT_CUT = 475  # midpoint of 150-800 range

SIZE_TIERS = {
    f'Small Rooms (150-{SQFT_CUT} sqft)': (150, SQFT_CUT),
    f'Large Rooms ({SQFT_CUT + 25}-800 sqft)': (SQFT_CUT + 25, 800),
}

# -- Setup ---------------------------------------------------------------------
edges = compute_decile_edges()
medians = decile_medians(edges)
deciles = np.arange(1, N_DECILES + 1)
xtick_labels = decile_tick_labels(edges)

tier_names = list(SIZE_TIERS.keys())
model_names = list(MODELS.keys())
n_models = len(model_names)

fig, axes = plt.subplots(2, n_models, figsize=(4.5 * n_models, 10), sharey=True)

for row, tier_name in enumerate(tier_names):
    lo_sqft, hi_sqft = SIZE_TIERS[tier_name]
    for col, model_name in enumerate(model_names):
        ax = axes[row, col]
        df_full = build_dataset(model_name, decile_edges=edges)

        # Filter: both options must be in this size tier
        mask = ((df_full['a_sqft'] >= lo_sqft) & (df_full['a_sqft'] <= hi_sqft) &
                (df_full['b_sqft'] >= lo_sqft) & (df_full['b_sqft'] <= hi_sqft))
        df = df_full[mask].copy()
        y = df['choice_A']
        n_obs = len(df)

        controls = ['d_stars', 'd_sqft_100', 'd_bed']

        # --- Non-parametric ---
        decile_vars = [f'dd_D{i}' for i in range(2, N_DECILES + 1)]
        X_np = sm.add_constant(df[controls + decile_vars])
        m_np = sm.Logit(y, X_np).fit(disp=False)

        np_coef = np.zeros(N_DECILES)
        np_se = np.zeros(N_DECILES)
        for i in range(2, N_DECILES + 1):
            np_coef[i - 1] = m_np.params[f'dd_D{i}']
            np_se[i - 1] = m_np.bse[f'dd_D{i}']

        # --- Log-price ---
        X_log = sm.add_constant(df[controls + ['d_log_price']])
        m_log = sm.Logit(y, X_log).fit(disp=False)
        beta_log = m_log.params['d_log_price']
        p_log = m_log.pvalues['d_log_price']
        implied_log = beta_log * (np.log(medians) - np.log(medians[0]))

        # --- Linear price ---
        X_lin = sm.add_constant(df[controls + ['d_price']])
        m_lin = sm.Logit(y, X_lin).fit(disp=False)
        beta_lin = m_lin.params['d_price']
        p_lin = m_lin.pvalues['d_price']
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
        ax.set_xticks(deciles)
        ax.set_xticklabels(xtick_labels, fontsize=6, rotation=45, ha='right')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if row == 0:
            ax.set_title(model_name, fontsize=12)
        if row == 1:
            ax.set_xlabel('Price decile', fontsize=9)

        # Annotation with coefficients and N
        ann = (f'ln(price): {beta_log:.3f}{sig_stars(p_log)}\n'
               f'linear:  {beta_lin:.5f}{sig_stars(p_lin)}\n'
               f'N = {n_obs:,}')
        ax.text(0.03, 0.03, ann, transform=ax.transAxes, fontsize=8,
                verticalalignment='bottom', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          edgecolor='#cccccc', alpha=0.9))

    axes[row, 0].set_ylabel(f'{tier_name}\nUtility (relative to D1)',
                            fontsize=10)

axes[1, -1].legend(frameon=False, fontsize=9, loc='upper right')

fig.suptitle('Parametric vs non-parametric price response by room size',
             fontsize=13, y=1.01)
fig.tight_layout()
fig.savefig(OUTPUT_FILE, dpi=200, bbox_inches='tight')
print(f'Plot saved to {OUTPUT_FILE}')
plt.show()
