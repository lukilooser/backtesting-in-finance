"""Part 4 at Level 1: PPI++ with the EWC variance, on the same simulated timelines as coverage_outside.

Run: pixi run python scripts/coverage_outside_ewc.py [--reps 1000] [--seed 0] [--n 180]
     -> data/results/coverage_outside_ewc.csv (+ .json)
In code: coverage_outside_ewc(XYParams(r2=0.6), n=180, m=400, n_rep=200)   ->  one row per method

Same designs, persistence of X_t, outside sizes m and seed as coverage_outside.py, and the same simulated
series (common random numbers), so the rows can be read next to coverage_outside.csv. Methods: the
Y_t-only intervals HAC (rule k), EWC (the Part 0 main interval) and self-normalised, then PPI++ with the
self-normalised variance and with the EWC variance (outside_data, ewc_terms), both with the predictor
cross-fitted on SELF_NORMALISED_FOLDS folds. lambda is tuned as in ppi_plus_ci.
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from coverage import FINAL, WORKERS, score
from coverage_outside import DESIGNS, OUTSIDE, PERSISTENCE, simulate_series
from inference import ewc_ci, hac_ci, newey_west_lag, self_normalised_ci
from outside_data import ppi_lambda, ppi_plus_ci

ROOT = Path(__file__).resolve().parents[1]
EWC_TERMS = Settings().ewc_terms
METHODS = ['hac', 'ewc', 'sn', 'ppi++_sn', 'ppi++_ewc']


def methods(n, ewc_terms=EWC_TERMS):
    """{name: (k, function series -> Interval)} for score(); a series is that of simulate_series."""
    k = newey_west_lag(n)

    def preview(s):
        return s[0][np.isfinite(s[0])]

    return {
        'hac': (k, lambda s, level, sided: hac_ci(preview(s), k=k, level=level, sided=sided)),
        'ewc': (ewc_terms, lambda s, level, sided: ewc_ci(preview(s), df=ewc_terms, level=level, sided=sided)),
        'sn': (None, lambda s, level, sided: self_normalised_ci(preview(s), level=level, sided=sided)),
        'ppi++_sn': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[4], k=k, level=level, sided=sided, self_normalised=True)),
        'ppi++_ewc': (ewc_terms, lambda s, level, sided: ppi_plus_ci(s[0], s[4], k=k, level=level, sided=sided, ewc_terms=ewc_terms)),
    }


def coverage_outside_ewc(params, n, m, n_rep=1000, seed=0, level=FINAL.confidence):
    """score() of the five methods on n_rep simulated timelines, plus the mean tuned lambda of PPI++."""
    data = simulate_series(params, n, m, n_rep, seed)
    table = score(data, params.theta, methods(n), level)
    lam = np.mean([ppi_lambda(s[0], s[4], newey_west_lag(n)) for s in data])
    table['mean_lambda'] = np.where(table.method.str.startswith('ppi++'), lam, np.nan)
    return table


def _cell(job):
    name, params, x_ar, m, n, n_rep, seed = job
    return coverage_outside_ewc(replace(params, x_ar=x_ar), n, m, n_rep, seed).assign(design=name, x_ar=x_ar, m=m, n=n)


def run_study(n=180, n_rep=1000, seed=0, designs=None, persistence=PERSISTENCE, outside=OUTSIDE, workers=1):
    """coverage_outside_ewc() over the grid; cells run on `workers` processes (None: one per core)."""
    designs = DESIGNS if designs is None else designs
    jobs = [(name, params, x_ar, m, n, n_rep, seed) for name, params in designs.items() for x_ar in persistence
            for m in outside]
    if workers == 1:
        tables = [_cell(job) for job in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as pool:
            tables = list(pool.map(_cell, jobs))
    columns = ['design', 'x_ar', 'm', 'n', 'method', 'k', 'coverage', 'mc_se', 'margin', 'mean_lambda',
               'buy', 'false_buy', 'mde']
    return pd.concat(tables, ignore_index=True)[columns]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=1000, help='replications per cell')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n', type=int, default=180, help='preview dates')
    args = parser.parse_args()

    results = run_study(args.n, args.reps, args.seed, workers=WORKERS if WORKERS > 1 else None)
    out = ROOT / 'data' / 'results' / 'coverage_outside_ewc.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    out.with_suffix('.json').write_text(json.dumps({'reps': args.reps, 'seed': args.seed, 'n': args.n,
                                                    'ewc_terms': EWC_TERMS}, indent=2))
    coverage = results.pivot_table(index=['design', 'x_ar', 'm'], columns='method', values='coverage',
                                   sort=False)[METHODS]
    width = results.pivot_table(index=['design', 'x_ar', 'm'], columns='method', values='margin',
                                sort=False)[METHODS]
    print('Coverage (%)\n', (100 * coverage).round(1).to_string())
    print('\nMargin relative to EWC\n', width.div(width.ewc, axis=0).round(3).to_string())
    print(f'Saved {out.relative_to(ROOT)} (Monte Carlo se of a 90% coverage: '
          f'{100 * np.sqrt(0.9 * 0.1 / args.reps):.1f} points)')


if __name__ == '__main__':
    main()
