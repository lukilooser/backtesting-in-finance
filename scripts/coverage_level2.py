"""Level 2 coverage study: the interval methods on the pipeline's own Y_t, against the oracle theta*.

Run: pixi run python scripts/level2.py oracle            (once: data/results/level2_oracle.csv)
     pixi run python scripts/coverage_level2.py [--reps 1000] [--workers N] [--reuse]
     -> data/results/coverage_level2.csv (+ .json), the simulated series in data/results/level2_ys.npz
        and report/figures/bootstrap_level2.pdf (HAC and bootstrap: coverage and width)
In code: run_study(DESIGNS, Settings(), oracle, n_rep=50)   ->  same columns as the Level 1 study

Each replication simulates a fresh synthetic panel (seeds 0, 1, ...; the oracle runs use seeds from
level2.ORACLE_SEED on), runs the pipeline with the Part 0 settings and keeps its n values of Y_t.
Unlike Level 1, the dependence of Y_t is whatever the pipeline produces (overlapping windows, turnover
costs, a persistent payoff of Z), so this checks the methods on realistic series. The methods and
their names are those of the Level 1 study. theta* comes from the oracle run. The 'oracle' interval
uses Omega = n Var(Y_bar) measured across the replications themselves (about +/- 6% with 500 of
them), not the oracle run's estimate (about +/- 22% from 40 panel means, too imprecise here).
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from config import Settings
from coverage import BLOCK_LENGTHS, LAGS, methods, plot_bootstrap, score, with_andrews_k
from inference import long_run_variance
from level2 import DESIGNS, pipeline_ys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'


def read_oracle(path=RESULTS / 'level2_oracle.csv'):
    """{design: theta*} from the oracle run of level2.py."""
    if not path.exists():
        raise SystemExit(f'{path} is missing: run `pixi run python scripts/level2.py oracle`')
    table = pd.read_csv(path, keep_default_na=False, na_values=[''])
    return {row.design: row.theta for row in table.itertuples()}


def dependence(ys, k=12):
    """Average lag-1 autocorrelation of the series and average Omega_hat(k) / gamma_0_hat."""
    d = ys - ys.mean(axis=1, keepdims=True)
    acf1 = ((d[:, 1:] * d[:, :-1]).sum(axis=1) / (d * d).sum(axis=1)).mean()
    ratio = np.mean([long_run_variance(y, k) / long_run_variance(y, 0) for y in ys])
    return float(acf1), float(ratio)


def run_study(designs, settings, oracle, n_rep=1000, workers=None, ys=None):
    """Score every Level 1 method on n_rep pipeline series per design.

    `oracle` is {design: theta*}; `ys` optionally gives the series already simulated
    ({design: array (n_rep, n)}). The 'oracle' method uses Omega = n Var(Y_bar) across the series.
    Extra columns: sd_ybar (the true sd of Y_bar, across the series), acf1 and omega_ratio (average
    lag-1 autocorrelation and Omega_hat(12) / gamma_0_hat within a series). Returns (table, series).
    """
    ys = {} if ys is None else dict(ys)
    tables = []
    for name, params in designs.items():
        if name not in ys:
            ys[name] = pipeline_ys(params, settings, range(n_rep), workers)
        n = ys[name].shape[1]
        sd_ybar = float(ys[name].mean(axis=1).std(ddof=1))
        compared = methods(SimpleNamespace(long_run_variance=n * sd_ybar ** 2), n, LAGS, BLOCK_LENGTHS)
        acf1, ratio = dependence(ys[name])
        tables.append(with_andrews_k(score(ys[name], oracle[name], compared), ys[name])
                      .assign(design=name, n=n, sd_ybar=sd_ybar, acf1=acf1, omega_ratio=ratio))
    columns = ['design', 'n', 'method', 'k', 'coverage', 'mc_se', 'mean_width', 'buy', 'dont_buy', 'wrong_call',
               'sd_ybar', 'acf1', 'omega_ratio']
    return pd.concat(tables, ignore_index=True)[columns], ys


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=1000, help='synthetic panels per design')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--reuse', action='store_true', help='rescore the series saved by an earlier run')
    args = parser.parse_args()
    settings = Settings()
    oracle = read_oracle()
    stored = RESULTS / 'level2_ys.npz'

    ys = None
    if args.reuse:
        with np.load(stored) as saved:
            ys = {name: saved[name] for name in saved.files}
    results, ys = run_study(DESIGNS, settings, oracle, args.reps, args.workers, ys)
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stored, **ys)
    out = RESULTS / 'coverage_level2.csv'
    results.to_csv(out, index=False)
    meta = {'reps': {name: len(y) for name, y in ys.items()}, 'settings': settings.to_dict(), 'theta': oracle,
            'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    plot_bootstrap(results, ROOT / 'report' / 'figures' / 'bootstrap_level2.pdf')

    table = results.pivot_table(index='design', columns='method', values='coverage', sort=False)
    print((100 * table).round(1).to_string())
    print(results.groupby('design', sort=False)[['sd_ybar', 'acf1', 'omega_ratio']].first().round(5).to_string())
    print(f'Saved {out.relative_to(ROOT)} and the figures in report/figures/')


if __name__ == '__main__':
    main()
