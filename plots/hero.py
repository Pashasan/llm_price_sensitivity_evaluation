"""
Generate a polished, presentation-quality plot of non-parametric price
response curves for three LLMs (Qwen3 4B, Gemma3 4B, Llama 3.2 3B).
Designed for LinkedIn / social media sharing.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import font_manager

# -- Data ----------------------------------------------------------------------
CSV_FILE = 'nonparametric_decile_coefficients.csv'
OUTPUT_FILE = 'linkedin_price_sensitivity.png'

KEEP_MODELS = ['Qwen3 4B', 'Gemma3 4B', 'Llama3.2 3B']

df = pd.read_csv(CSV_FILE)
df = df[df['model'].isin(KEEP_MODELS)]

# Price labels for x-axis
PRICE_LABELS = ['$28', '$51', '$93', '$179', '$334',
                '$609', '$1.1k', '$2.1k', '$3.8k', '$7.2k']

# -- Style ---------------------------------------------------------------------
DARK_BG = '#0d1117'
CARD_BG = '#161b22'
GRID_COLOR = '#21262d'
TEXT_COLOR = '#e6edf3'
SUBTLE_TEXT = '#8b949e'
ZERO_LINE = '#30363d'

MODEL_STYLES = {
    'Qwen3 4B':    {'color': '#58a6ff', 'marker': 'o', 'label': 'Qwen3 4B'},
    'Gemma3 4B':   {'color': '#f78166', 'marker': 's', 'label': 'Gemma3 4B'},
    'Llama3.2 3B': {'color': '#7ee787', 'marker': '^', 'label': 'Llama 3.2 3B'},
}

plt.rcParams.update({
    'figure.facecolor': DARK_BG,
    'axes.facecolor': CARD_BG,
    'axes.edgecolor': GRID_COLOR,
    'axes.labelcolor': TEXT_COLOR,
    'text.color': TEXT_COLOR,
    'xtick.color': SUBTLE_TEXT,
    'ytick.color': SUBTLE_TEXT,
    'legend.facecolor': CARD_BG,
    'legend.edgecolor': GRID_COLOR,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Segoe UI', 'Helvetica Neue', 'Arial', 'sans-serif'],
    'font.size': 11,
})

# -- Plot ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))

for model_name in KEEP_MODELS:
    sub = df[df['model'] == model_name].sort_values('decile')
    x = sub['decile'].values
    y = sub['coef'].values
    se = sub['se'].values
    s = MODEL_STYLES[model_name]

    ax.fill_between(x, y - se, y + se, alpha=0.12, color=s['color'])
    ax.plot(x, y, marker=s['marker'], color=s['color'], label=s['label'],
            linewidth=2.2, markersize=7, markeredgecolor='white',
            markeredgewidth=0.8, zorder=3)

# Zero reference line
ax.axhline(0, color=ZERO_LINE, linewidth=1, linestyle='-', zorder=1)

# Grid
ax.yaxis.set_major_locator(mticker.MultipleLocator(1))
ax.grid(axis='y', color=GRID_COLOR, linewidth=0.5, alpha=0.7)
ax.grid(axis='x', color=GRID_COLOR, linewidth=0.5, alpha=0.3)

# Axes
ax.set_xlabel('Price per night (decile median)', fontsize=12, labelpad=10)
ax.set_ylabel('Price utility coefficient\n(relative to cheapest decile)',
              fontsize=12, labelpad=10)
ax.set_xticks(range(1, 11))
ax.set_xticklabels(PRICE_LABELS, fontsize=10)

# Remove top/right spines
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['bottom'].set_color(GRID_COLOR)
ax.spines['left'].set_color(GRID_COLOR)

# Legend
legend = ax.legend(frameon=True, loc='lower left', fontsize=11,
                   borderpad=0.8, handlelength=2.5)
legend.get_frame().set_facecolor(CARD_BG)
legend.get_frame().set_edgecolor(GRID_COLOR)
legend.get_frame().set_alpha(0.9)
for text in legend.get_texts():
    text.set_color(TEXT_COLOR)

# Title
ax.set_title('How Price-Sensitive Are LLMs?',
             fontsize=18, fontweight='bold', pad=20, color=TEXT_COLOR)

# Subtitle
ax.text(0.5, 1.02,
        'Non-parametric price response from 7,200 binary hotel room choices per model',
        transform=ax.transAxes, ha='center', va='bottom',
        fontsize=10.5, color=SUBTLE_TEXT)

# Annotation arrow for the steepest model
ax.annotate('Qwen3: strongest\nprice sensitivity',
            xy=(9, -6.45), xytext=(6.5, -7.0),
            fontsize=9, color='#58a6ff', alpha=0.85,
            arrowprops=dict(arrowstyle='->', color='#58a6ff', alpha=0.5, lw=1.2),
            ha='center')

# Annotation for the threshold effect
ax.annotate('Gemma3: insensitive\nbelow ~$300',
            xy=(4, -0.05), xytext=(2.2, -2.2),
            fontsize=9, color='#f78166', alpha=0.85,
            arrowprops=dict(arrowstyle='->', color='#f78166', alpha=0.5, lw=1.2),
            ha='center')

fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUTPUT_FILE, dpi=250, bbox_inches='tight',
            facecolor=DARK_BG, edgecolor='none')
print(f'Plot saved to {OUTPUT_FILE}')
plt.close()
