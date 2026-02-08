"""
Estimate binary logit models on conjoint data, separately for each LLM.
Two specifications per LLM: (1) log-price, (2) linear price.
Saves formatted results to estimate_logit_results.txt.
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import statsmodels.api as sm
from config import MODELS, build_dataset

OUTPUT_FILE = 'estimate_logit_results.txt'


def estimate_logit(df, price_var):
    """Estimate binary logit with the given price variable."""
    X = df[['d_stars', 'd_sqft_100', 'd_bed', price_var]].copy()
    X = sm.add_constant(X)
    y = df['choice_A']
    return sm.Logit(y, X).fit(disp=False)


def format_results(model, spec_label):
    """Format one model's results as a string block."""
    lines = []
    lines.append(f'  Specification: {spec_label}')
    lines.append(f'  {"-" * 70}')
    lines.append(f'  {"Variable":<20s} {"Coef":>10s} {"Std Err":>10s} '
                 f'{"z":>8s} {"P>|z|":>8s} {"Sig":>5s}')
    lines.append(f'  {"-" * 70}')

    for var in model.params.index:
        coef = model.params[var]
        se = model.bse[var]
        z = model.tvalues[var]
        p = model.pvalues[var]
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        lines.append(f'  {var:<20s} {coef:>10.4f} {se:>10.4f} '
                     f'{z:>8.3f} {p:>8.4f} {sig:>5s}')

    lines.append(f'  {"-" * 70}')
    lines.append(f'  N observations:     {int(model.nobs):>10d}')
    lines.append(f'  Log-likelihood:     {model.llf:>10.2f}')
    lines.append(f'  Null log-lik:       {model.llnull:>10.2f}')
    lines.append(f'  Pseudo R-squared:   {model.prsquared:>10.4f}')
    lines.append(f'  AIC:                {model.aic:>10.2f}')
    lines.append(f'  BIC:                {model.bic:>10.2f}')
    lines.append('')

    return '\n'.join(lines)


# -- Main ---------------------------------------------------------------------
out = []
out.append('=' * 78)
out.append('LOGIT ESTIMATION RESULTS -- Parametric Price Specifications')
out.append('=' * 78)
out.append('')

for model_name in MODELS:
    df = build_dataset(model_name)

    out.append('=' * 78)
    out.append(f'  MODEL: {model_name}')
    out.append('=' * 78)
    out.append('')

    m_log = estimate_logit(df, 'd_log_price')
    out.append(format_results(
        m_log, 'Log-price  (d_log_price = ln(a_price) - ln(b_price))'))

    m_lin = estimate_logit(df, 'd_price')
    out.append(format_results(
        m_lin, 'Linear price  (d_price = a_price - b_price)'))

out.append('=' * 78)
out.append('Significance: * p<0.05, ** p<0.01, *** p<0.001')
out.append('Bed type ranking: single=0, double=1, queen=2, king=3')
out.append('=' * 78)

report = '\n'.join(out)
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    f.write(report)

print(report)
print(f'\nResults saved to {OUTPUT_FILE}')
