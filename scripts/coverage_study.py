"""Coverage studies: score interval methods on many Y series whose true mean theta is known.

Run: pixi run python scripts/coverage_study.py  (Level 1 grid -> data/results/level1.csv and .json)
In code:
    ys = simulate_y(YParams(ar=0.3), n=100, reps=2000)       # or Y series from the pipeline (Level 2)
    summary = summarise(score(ys, theta=0.0))                # coverage, width, bias per method

Simulating and scoring are separate, so new interval methods can be scored on the same series.
"""
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from inference import hac_ci, naive_ci
from simulate_y import YParams, simulate_y

RESULTS = Path(__file__).resolve().parents[1] / 'data' / 'results'
METHODS = {'naive': naive_ci, 'hac': hac_ci, 'hac_k12': partial(hac_ci, k=12)}


def score(ys, theta, methods=None):
    """One row per (replication, method): the interval and whether it contains theta."""
    methods = METHODS if methods is None else methods
    rows = []
    for rep, y in enumerate(ys):
        for name, method in methods.items():
            ci = method(y)
            rows.append({'rep': rep, 'method': name, 'n': len(y), 'estimate': ci.estimate, 'se': ci.se,
                         'low': ci.low, 'high': ci.high})
    results = pd.DataFrame(rows)
    results['theta'] = theta
    results['covered'] = (results.low <= theta) & (theta <= results.high)
    return results


def summarise(results):
    """Per method: coverage with its Monte Carlo standard error, width, bias, RMSE and decisions.

    Decisions: 'buy' if the interval lies above 0, 'dont_buy' if below 0, otherwise inconclusive.
    A wrong call is a conclusive decision on the opposite side of the true theta.
    """
    def one(r):
        theta, c = r.theta.iloc[0], r.covered.mean()
        buy, dont = r.low > 0, r.high < 0
        wrong = (buy & (theta < 0)) | (dont & (theta > 0))
        return pd.Series({
            'reps': len(r), 'coverage': c, 'coverage_mc_se': np.sqrt(c * (1 - c) / len(r)),
            'mean_width': (r.high - r.low).mean(), 'bias': (r.estimate - theta).mean(),
            'rmse': np.sqrt(((r.estimate - theta) ** 2).mean()),
            'buy': buy.mean(), 'dont_buy': dont.mean(), 'wrong_call': wrong.mean(),
        })
    return results.groupby('method', sort=False)[list(results.columns)].apply(one)


def naive_coverage_theory(params, level=0.95):
    """Large-n coverage of the naive interval: it uses sd^2 where the truth is Omega."""
    z = NormalDist().inv_cdf((1 + level) / 2)
    return 2 * NormalDist().cdf(z * params.sd / np.sqrt(params.long_run_variance)) - 1


# Level 1 grid: dependence phi crossed with a clean design (normal, no regimes) and a harsh one
# (Student-t 5 shocks, persistent volatility regimes: the YParams defaults).
CLEAN = YParams(tail_df=None, vol_ratio=1.0)
HARSH = YParams()
WORLDS = {f'{name}, ar {ar}': replace(base, ar=ar)
          for ar in (0.0, 0.3, 0.6) for name, base in [('clean', CLEAN), ('harsh', HARSH)]}
SIZES = (50, 100, 200)
REPS = 2000


def level1(worlds=None, sizes=SIZES, reps=REPS, seed=0):
    """Summary table over worlds x preview lengths; each cell uses its own independent seed."""
    worlds = WORLDS if worlds is None else worlds
    tables = []
    for i, (world, params) in enumerate(worlds.items()):
        for j, n in enumerate(sizes):
            ys = simulate_y(params, n, reps, seed=seed + 100 * i + j)
            table = summarise(score(ys, params.theta)).reset_index()
            table.insert(0, 'n', n)
            table.insert(0, 'world', world)
            table['naive_theory'] = naive_coverage_theory(params)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def main():
    table = level1()
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / 'level1.csv', index=False)
    meta = {'reps': REPS, 'sizes': SIZES, 'seed': 0, 'methods': list(METHODS),
            'worlds': {w: p.to_dict() for w, p in WORLDS.items()}}
    (RESULTS / 'level1.json').write_text(json.dumps(meta, indent=2))
    wide = table.pivot_table(index=['world', 'n'], columns='method', values='coverage', sort=False)
    wide['naive_theory'] = table.groupby(['world', 'n'], sort=False).naive_theory.first()
    print(f'Coverage of 95% intervals ({REPS} replications per cell, Monte Carlo se about 0.5 points):')
    print((100 * wide).round(1).to_string())
    print('Saved data/results/level1.csv and level1.json')


if __name__ == '__main__':
    main()
