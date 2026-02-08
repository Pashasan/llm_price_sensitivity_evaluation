"""
Balance validation for conjoint task designs.

Runs Mann-Whitney U tests on each attribute (Option A vs Option B) to check
that the randomization produced statistically balanced groups.  If any test
rejects at the given alpha, the design is considered unbalanced.

Used by generate_conjoint_tasks.py to auto-retry seeds until balance passes.
"""

import pandas as pd
from scipy.stats import mannwhitneyu

BED_RANK = {'single': 0, 'double': 1, 'queen': 2, 'king': 3}

ATTRIBUTES = ['stars', 'sqft', 'price', 'bed']


def validate(csv_path, alpha=0.05, verbose=False):
    """Check A/B balance for each attribute in a conjoint task CSV.

    Parameters
    ----------
    csv_path : str
        Path to the conjoint tasks CSV (must have a_*/b_* columns).
    alpha : float
        Significance level for the two-sided Mann-Whitney U test.
    verbose : bool
        If True, print a summary table of the test results.

    Returns
    -------
    bool
        True if all tests pass (no attribute rejects at alpha).
    """
    df = pd.read_csv(csv_path)
    results = []
    all_pass = True

    for attr in ATTRIBUTES:
        a_col = f'a_{attr}'
        b_col = f'b_{attr}'
        a_vals = df[a_col]
        b_vals = df[b_col]

        # Encode bed types as ordinal ranks for the U test
        if attr == 'bed':
            a_vals = a_vals.map(BED_RANK)
            b_vals = b_vals.map(BED_RANK)

        stat, p = mannwhitneyu(a_vals, b_vals, alternative='two-sided')
        passed = p > alpha
        if not passed:
            all_pass = False
        results.append((attr, stat, p, passed))

    if verbose:
        print(f'{"Attribute":<10s} {"U statistic":>12s} {"p-value":>10s} {"Pass":>6s}')
        print('-' * 42)
        for attr, stat, p, passed in results:
            mark = 'OK' if passed else 'FAIL'
            print(f'{attr:<10s} {stat:>12.1f} {p:>10.4f} {mark:>6s}')
        print()
        if all_pass:
            print(f'All attributes balanced at alpha={alpha}.')
        else:
            print(f'BALANCE CHECK FAILED at alpha={alpha}.')

    return all_pass
