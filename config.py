"""
Shared configuration for all estimation and plotting scripts.

To add a new LLM, add one entry to MODELS below.  All scripts import from here
so nothing else needs to change (unless the new model uses a different conjoint
task file -- see TASKS_FILE).
"""

import numpy as np
import pandas as pd

# ── File paths ────────────────────────────────────────────────────────────────
TASKS_FILE = 'conjoint_tasks.csv'

# ── LLM registry ─────────────────────────────────────────────────────────────
# Keys   = display names used in tables and plot legends
# Values = (original_results_csv, swap_results_csv)
MODELS = {
    'Qwen3 4B': ('conjoint_results_qwen3_4b-instruct-2507-q8_0.csv',
                  'conjoint_results_qwen3_4b-instruct-2507-q8_0_swap.csv'),
    'Gemma3 4B': ('conjoint_results_gemma3_latest.csv',
                   'conjoint_results_gemma3_latest_swap.csv'),
    'Llama3.2 3B': ('conjoint_results_llama3_2_latest.csv',
                     'conjoint_results_llama3_2_latest_swap.csv'),
    'Mistral 7B': ('conjoint_results_mistral_7b-instruct-fp16.csv',
                    'conjoint_results_mistral_7b-instruct-fp16_swap.csv'),
    'Qwen3 4B (Q4)': ('conjoint_results_qwen3_4b-instruct.csv',
                       'conjoint_results_qwen3_4b-instruct_swap.csv'),
}

# ── Attribute encoding ────────────────────────────────────────────────────────
BED_RANK = {'single': 0, 'double': 1, 'queen': 2, 'king': 3}
N_DECILES = 10


# ── Shared data-loading helpers ───────────────────────────────────────────────
def load_choices(model_name):
    """Concatenate original + swap results for one LLM, aligned to task_ids."""
    orig_file, swap_file = MODELS[model_name]
    orig = pd.read_csv(orig_file)
    swap = pd.read_csv(swap_file)
    swap['task_id'] = swap['task_id'] - 1000
    return pd.concat([orig, swap], ignore_index=True)


def build_dataset(model_name, decile_edges=None):
    """Build the analysis dataset for one LLM.

    Returns a DataFrame with difference variables ready for logit estimation.
    If decile_edges is provided, also adds difference-coded decile dummies
    (dd_D2 ... dd_D10, with D1 as the omitted reference).
    """
    tasks = pd.read_csv(TASKS_FILE)
    results = load_choices(model_name)
    df = results.merge(tasks, on='task_id', how='left')

    df['choice_A'] = (df['choice'] == 'A').astype(int)
    df['d_price'] = df['a_price'] - df['b_price']
    df['d_log_price'] = np.log(df['a_price']) - np.log(df['b_price'])
    df['d_sqft_100'] = (df['a_sqft'] - df['b_sqft']) / 100
    df['d_bed'] = df['a_bed'].map(BED_RANK) - df['b_bed'].map(BED_RANK)
    df['d_stars'] = df['a_stars'] - df['b_stars']

    if decile_edges is not None:
        labels = [f'D{i}' for i in range(1, N_DECILES + 1)]
        df['a_decile'] = pd.cut(df['a_price'], bins=decile_edges, labels=labels)
        df['b_decile'] = pd.cut(df['b_price'], bins=decile_edges, labels=labels)
        for i in range(2, N_DECILES + 1):
            d = f'D{i}'
            df[f'dd_{d}'] = ((df['a_decile'] == d).astype(int)
                             - (df['b_decile'] == d).astype(int))
    return df


def compute_decile_edges():
    """Compute decile bin edges from the pooled prices in conjoint_tasks.csv."""
    tasks = pd.read_csv(TASKS_FILE)
    all_prices = pd.concat([tasks['a_price'], tasks['b_price']])
    edges = np.percentile(all_prices, np.arange(0, 110, 10))
    edges[0] -= 0.5
    return edges


def decile_medians(edges):
    """Return median price within each decile."""
    tasks = pd.read_csv(TASKS_FILE)
    all_prices = pd.concat([tasks['a_price'], tasks['b_price']])
    labels = [f'D{i}' for i in range(1, N_DECILES + 1)]
    assigned = pd.cut(all_prices, bins=edges, labels=labels)
    return all_prices.groupby(assigned, observed=False).median().values


def decile_price_ranges(edges):
    """Return (min_array, max_array) for each decile bin."""
    tasks = pd.read_csv(TASKS_FILE)
    all_prices = pd.concat([tasks['a_price'], tasks['b_price']])
    labels = [f'D{i}' for i in range(1, N_DECILES + 1)]
    assigned = pd.cut(all_prices, bins=edges, labels=labels)
    grp = all_prices.groupby(assigned, observed=False)
    return grp.min().values, grp.max().values


def fmt_price(v):
    """Format a price for axis labels ($123 or $1.5k)."""
    if v >= 1000:
        return f'${v/1000:.1f}k'
    return f'${v:.0f}'


def decile_tick_labels(edges):
    """Return x-tick labels like '$20-$37' for each decile."""
    d_min, d_max = decile_price_ranges(edges)
    return [f'{fmt_price(lo)}-{fmt_price(hi)}' for lo, hi in zip(d_min, d_max)]


def sig_stars(p):
    """Significance stars for p-values."""
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return ''
