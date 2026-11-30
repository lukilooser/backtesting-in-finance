"""Preview length (Part 0 point 21): how many measured months the one-sided 90% rule needs, and what the
real data say with shorter previews.

Run: pixi run python scripts/preview_length.py [--reps 2000]     (synthetic study, a few minutes)
     -> data/results/preview_length.csv and the minimum months per dependence regime
In code: preview_table(y, dates, settings, regime)   ->  the shorter-preview table of the final run

A preview of T years is ell = 5 years of training (Part 0 point 2) followed by T - 5 years of measured
months (Y_t). Shorter previews ending at the same date (December 2019) have exactly the same Y_t on their
measured months, since each month uses only the 60 months before it: the table recomputes the Part 0
bounds on the last n months of the main run, with the features of the main run.

Reliability (fixed before the final run): a length is reliable if, in the synthetic study, the main
interval (one-sided 90% EWC lower bound, Part 0 points 9-11) keeps a coverage of at least RELIABLE from that
number of measured months on, in the design whose dependence Omega/gamma_0 (2, 4 or 7: AR(1) with phi =
1/3, 0.6, 0.75, volatility regimes and t_5 shocks) is the smallest at least as large as the ratio R
estimated on the real data (point 19). Above R = 7 no length is guaranteed (long memory, Section
"Level 2 results").
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from compare_methods import interval_functions
from simulate_y import YParams, simulate_y

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
LEVEL = 0.90                     # Part 0 (amended): one-sided 90% lower bounds
RELIABLE = 0.885                 # coverage at least 88.5%: false buys at most 11.5% for a 10% target
N_GRID = (12, 24, 36, 48, 60, 90, 120, 180, 240)
DESIGNS = {2.0: YParams(phi=1 / 3), 4.0: YParams(phi=0.6), 7.0: YParams(phi=0.75)}   # Omega/gamma_0: design
STUDY_METHODS = ('ewc_df8', 'self_norm', 'hac_andrews', 'boot_rule', 'naive', 'oracle')
MAIN = 'ewc_df8'

# Smallest number of measured months from which the main bound is reliable, by Omega/gamma_0 of the design,
# from `pixi run python scripts/preview_length.py` (2000 series per cell, seed 0) on 30 November 2026.
MINIMUM_MONTHS = {2.0: 48, 4.0: 90, 7.0: 180}

# Lengths of the real-data table: measured months (preview = 5 years more), most recent first in time.
TABLE_MONTHS = (12, 24, 60, 120, 180)


def coverage_by_length(params, n_grid=N_GRID, n_rep=2000, seed=0, methods=STUDY_METHODS):
    """One row per n and method: share of one-sided 90% lower bounds at most theta, and its Monte Carlo se."""
    rows = []
    for n in n_grid:
        ys = simulate_y(params, n, n_rep, seed)
        functions = interval_functions(n, params.long_run_variance)
        for key in methods:
            low = np.array([functions[key](y, level=LEVEL, sided='lower').low for y in ys])
            covered = float((low <= params.theta).mean())
            rows.append({'n': n, 'method': key, 'coverage': covered,
                         'mc_se': float(np.sqrt(covered * (1 - covered) / n_rep))})
    return pd.DataFrame(rows)


def minimum_months(table, method=MAIN, threshold=RELIABLE):
    """Smallest n of the grid from which `method` keeps a coverage of at least `threshold` at every larger n
    of the grid; None if it never does."""
    rows = table[table.method == method].sort_values('n')
    ok = (rows.coverage >= threshold).to_numpy()
    for i in range(len(ok)):
        if ok[i:].all():
            return int(rows.n.iloc[i])
    return None


def run_study(n_rep=2000, seed=0):
    tables = [coverage_by_length(params, n_rep=n_rep, seed=seed).assign(ratio=ratio)
              for ratio, params in DESIGNS.items()]
    return pd.concat(tables, ignore_index=True)[['ratio', 'n', 'method', 'coverage', 'mc_se']]


def minimum_for(ratio):
    """Minimum measured months for an estimated Omega/gamma_0: the entry of the smallest design ratio at
    least as large; None (no length guaranteed) above the largest design."""
    for design in sorted(MINIMUM_MONTHS):
        if ratio <= design:
            return MINIMUM_MONTHS[design]
    return None


def preview_table(y, dates, settings, ratio, months=TABLE_MONTHS):
    """The shorter-preview table of the final run: for each number n of measured months (the last n of the
    main run), the preview length, the one-sided bounds of the main (EWC) and self-normalised intervals, the
    decision of the main bound and whether that length is reliable for the dependence ratio estimated on
    the whole series (point 19)."""
    from inference import ewc_ci, self_normalised_ci
    y = np.asarray(y, dtype=float)
    dates = np.asarray(dates)
    minimum = minimum_for(ratio)
    rows = []
    for n in months:
        if n > len(y):
            continue
        part = y[-n:]
        main = ewc_ci(part, df=settings.ewc_terms, level=settings.confidence, sided=settings.sided)
        sn = self_normalised_ci(part, level=settings.confidence, sided=settings.sided)
        rows.append({'measured_months': n, 'preview_years': (settings.window + n) / 12,
                     'first_month': dates[-n], 'last_month': dates[-1], 'mean_y': float(part.mean()),
                     'ewc_low': main.low, 'self_norm_low': sn.low,
                     'decision': 'Z has value' if main.low > 0 else 'no evidence of value',
                     'reliable': minimum is not None and n >= minimum})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=2000)
    args = parser.parse_args()
    results = run_study(args.reps)
    RESULTS.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS / 'preview_length.csv', index=False)
    found = {ratio: minimum_months(results[results.ratio == ratio]) for ratio in DESIGNS}
    (RESULTS / 'preview_length.json').write_text(json.dumps({'reps': args.reps, 'minimum_months': found}, indent=2))
    table = results.pivot_table(index=['ratio', 'n'], columns='method', values='coverage', sort=False)
    print((100 * table[list(STUDY_METHODS)]).round(1).to_string())
    print(f'\nMinimum measured months for the main bound (coverage >= {RELIABLE:.1%}): {found}')
    print(f'Constants in this file: {MINIMUM_MONTHS}')


if __name__ == '__main__':
    main()
