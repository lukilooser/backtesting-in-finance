"""Level 2 coverage study: the interval methods on the pipeline's own Y_t, against the oracle theta*.

Run: pixi run python scripts/stock.py build      (once: the stored pipeline series 'L2 <design>')
     pixi run python scripts/coverage_level2.py [--n 180]
     -> data/results/coverage_level2.csv (+ .json), data/results/level2_oracle.csv (theta* of the stock)
        and report/figures/bootstrap_level2.pdf (HAC and bootstrap: coverage and margin)
In code: run_study(DESIGNS, n=180)   ->  same columns as the Level 1 study

Each stored series is the pipeline run with the Part 0 settings on a fresh synthetic panel (seeds 0, 1,
...; the oracle runs use seeds from level2.ORACLE_SEED on); the study scores its first n measured
months at the Part 0 rule (one-sided 90% lower bound). Unlike Level 1, the dependence of Y_t is whatever
the pipeline produces (overlapping windows, turnover costs, a persistent payoff of Z), so this checks
the methods on realistic series. The methods and their names are those of the Level 1 study. The
'oracle' bound uses Omega = n Var(Y_bar) measured across the stored series themselves (about +/- 4.5%
with 1000 of them), not the oracle run's estimate (about +/- 22% from 40 panel means).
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
from level2 import DESIGNS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
N = 180   # measured months of our preview


def read_oracle(path=RESULTS / 'level2_oracle.csv'):
    """{design: theta*} as saved by main() (the theta* of the stored Level 2 scenarios)."""
    if not path.exists():
        raise SystemExit(f'{path} is missing: run `pixi run python scripts/coverage_level2.py`')
    table = pd.read_csv(path, keep_default_na=False, na_values=[''])
    return {row.design: row.theta for row in table.itertuples()}


def stored_series(designs=DESIGNS, n=N):
    """({design: first n months of the stored series}, {design: theta*}, {design: se of theta*})."""
    from stock import load
    stocks = {name: load(f'L2 {name}') for name in designs}
    return ({name: s.first(n) for name, s in stocks.items()}, {name: s.theta for name, s in stocks.items()},
            {name: s.theta_se for name, s in stocks.items()})


def dependence(ys, k=12):
    """Average lag-1 autocorrelation of the series and average Omega_hat(k) / gamma_0_hat."""
    d = ys - ys.mean(axis=1, keepdims=True)
    acf1 = ((d[:, 1:] * d[:, :-1]).sum(axis=1) / (d * d).sum(axis=1)).mean()
    ratio = np.mean([long_run_variance(y, k) / long_run_variance(y, 0) for y in ys])
    return float(acf1), float(ratio)


def run_study(designs, oracle, ys):
    """Score every Level 1 method on the pipeline series of each design.

    `oracle` is {design: theta*}, `ys` is {design: array (n_rep, n)}. The 'oracle' method uses Omega =
    n Var(Y_bar) across the series. Extra columns: sd_ybar (the true sd of Y_bar, across the series),
    acf1 and omega_ratio (average lag-1 autocorrelation and Omega_hat(12) / gamma_0_hat within a
    series). Returns (table, series).
    """
    tables = []
    for name in designs:
        n = ys[name].shape[1]
        sd_ybar = float(ys[name].mean(axis=1).std(ddof=1))
        compared = methods(SimpleNamespace(long_run_variance=n * sd_ybar ** 2), n, LAGS, BLOCK_LENGTHS)
        acf1, ratio = dependence(ys[name])
        tables.append(with_andrews_k(score(ys[name], oracle[name], compared), ys[name])
                      .assign(design=name, n=n, sd_ybar=sd_ybar, acf1=acf1, omega_ratio=ratio))
    columns = ['design', 'n', 'method', 'k', 'coverage', 'mc_se', 'margin', 'buy', 'false_buy', 'mde',
               'sd_ybar', 'acf1', 'omega_ratio']
    return pd.concat(tables, ignore_index=True)[columns], ys


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--n', type=int, default=N, help='measured months (first n of the stored series)')
    args = parser.parse_args()
    settings = Settings()
    ys, oracle, oracle_se = stored_series(DESIGNS, args.n)
    results, ys = run_study(DESIGNS, oracle, ys)
    RESULTS.mkdir(parents=True, exist_ok=True)
    # The series and theta* of this study, for the scripts that read them (compare_methods, boundaries).
    np.savez_compressed(RESULTS / 'level2_ys.npz', **ys)
    pd.DataFrame({'design': list(oracle), 'theta': list(oracle.values()), 'se': list(oracle_se.values())}).to_csv(
        RESULTS / 'level2_oracle.csv', index=False)
    out = RESULTS / 'coverage_level2.csv'
    results.to_csv(out, index=False)
    meta = {'reps': {name: len(y) for name, y in ys.items()}, 'n': args.n, 'stock': 'L2 <design>',
            'level': settings.confidence, 'sided': settings.sided, 'settings': settings.to_dict(), 'theta': oracle,
            'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    plot_bootstrap(results, ROOT / 'report' / 'figures' / 'bootstrap_level2.pdf')

    table = results.pivot_table(index='design', columns='method', values='coverage', sort=False)
    print((100 * table).round(1).to_string())
    print(results.groupby('design', sort=False)[['sd_ybar', 'acf1', 'omega_ratio']].first().round(5).to_string())
    print(f'Saved {out.relative_to(ROOT)} and the figures in report/figures/')


if __name__ == '__main__':
    main()
