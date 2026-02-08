"""
Non-parametric logit: replace parametric price with decile dummies.
Deciles computed from the pool of 7,200 prices (3,600 tasks x 2 options).
Decile dummies are difference-coded: dd_Dk = 1{a in Dk} - 1{b in Dk}.
D1 (lowest price decile) is the omitted reference category.

Saves:
  estimate_logit_nonparametric_results.txt  -- formatted regression tables
  nonparametric_decile_coefficients.csv     -- coefficients & SEs for plotting
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import pandas as pd
import statsmodels.api as sm
from config import (MODELS, TASKS_FILE, N_DECILES,
                    build_dataset, compute_decile_edges)

TXT_FILE = 'estimate_logit_nonparametric_results.txt'
CSV_FILE = 'nonparametric_decile_coefficients.csv'


def decile_summary(edges):
    """Return a DataFrame with min/median/max/count per decile."""
    tasks = pd.read_csv(TASKS_FILE)
    all_prices = pd.concat([tasks['a_price'], tasks['b_price']])
    labels = [f'D{i}' for i in range(1, N_DECILES + 1)]
    assigned = pd.cut(all_prices, bins=edges, labels=labels)
    grouped = all_prices.groupby(assigned, observed=False)
    return pd.DataFrame({
        'min': grouped.min(),
        'median': grouped.median(),
        'max': grouped.max(),
        'count': grouped.count(),
    })


def estimate_nonparametric(df):
    """Estimate logit with decile dummies (D1 omitted)."""
    decile_vars = [f'dd_D{i}' for i in range(2, N_DECILES + 1)]
    X_vars = ['d_stars', 'd_sqft_100', 'd_bed'] + decile_vars
    X = sm.add_constant(df[X_vars])
    y = df['choice_A']
    return sm.Logit(y, X).fit(disp=False)


# -- Main ----------------------------------------------------------------------
edges = compute_decile_edges()
dstats = decile_summary(edges)
decile_medians = dstats['median'].values

# -- Formatted text output -----------------------------------------------------
out = []
out.append('=' * 78)
out.append('NON-PARAMETRIC LOGIT -- Price Decile Dummies')
out.append('=' * 78)
out.append('')
out.append('Price decile definitions (based on 7,200 prices from conjoint_tasks.csv):')
out.append(f'  {"Decile":<8s} {"Min":>8s} {"Median":>8s} {"Max":>8s} {"Count":>6s}')
out.append(f'  {"-" * 46}')
for i in range(N_DECILES):
    d = f'D{i+1}'
    row = dstats.iloc[i]
    out.append(f'  {d:<8s} ${row["min"]:>7.0f} ${row["median"]:>7.0f} '
               f'${row["max"]:>7.0f} {row["count"]:>6.0f}')
out.append('')
out.append('Reference category: D1 (lowest price decile)')
out.append('Decile dummies are difference-coded: dd_Dk = 1{a in Dk} - 1{b in Dk}')
out.append('')

# -- Estimation & coefficient storage ------------------------------------------
coef_rows = []

for model_name in MODELS:
    df = build_dataset(model_name, decile_edges=edges)
    model = estimate_nonparametric(df)

    out.append('=' * 78)
    out.append(f'  MODEL: {model_name}')
    out.append('=' * 78)
    out.append(f'  {"Variable":<20s} {"Coef":>10s} {"Std Err":>10s} '
               f'{"z":>8s} {"P>|z|":>8s} {"Sig":>5s}')
    out.append(f'  {"-" * 70}')

    for var in model.params.index:
        coef = model.params[var]
        se = model.bse[var]
        z = model.tvalues[var]
        p = model.pvalues[var]
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        out.append(f'  {var:<20s} {coef:>10.4f} {se:>10.4f} '
                   f'{z:>8.3f} {p:>8.4f} {sig:>5s}')

    out.append(f'  {"-" * 70}')
    out.append(f'  N observations:     {int(model.nobs):>10d}')
    out.append(f'  Log-likelihood:     {model.llf:>10.2f}')
    out.append(f'  Null log-lik:       {model.llnull:>10.2f}')
    out.append(f'  Pseudo R-squared:   {model.prsquared:>10.4f}')
    out.append(f'  AIC:                {model.aic:>10.2f}')
    out.append(f'  BIC:                {model.bic:>10.2f}')
    out.append('')

    # Store decile coefficients for CSV (D1 = reference = 0)
    coef_rows.append({
        'model': model_name, 'decile': 1,
        'median_price': decile_medians[0], 'coef': 0.0, 'se': 0.0,
    })
    for i in range(2, N_DECILES + 1):
        var = f'dd_D{i}'
        coef_rows.append({
            'model': model_name, 'decile': i,
            'median_price': decile_medians[i - 1],
            'coef': model.params[var], 'se': model.bse[var],
        })

out.append('=' * 78)
out.append('Significance: * p<0.05, ** p<0.01, *** p<0.001')
out.append('Bed type ranking: single=0, double=1, queen=2, king=3')
out.append('=' * 78)

report = '\n'.join(out)
with open(TXT_FILE, 'w', encoding='utf-8') as f:
    f.write(report)
print(report)
print(f'\nResults saved to {TXT_FILE}')

# -- Save coefficient CSV for plotting -----------------------------------------
coef_df = pd.DataFrame(coef_rows)
coef_df.to_csv(CSV_FILE, index=False)
print(f'Decile coefficients saved to {CSV_FILE}')
