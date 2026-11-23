"""Part 4 imputation study (level2_impute) on panels with the dimensions of the real data.

Run: pixi run python scripts/level2_impute_realistic.py [--reps 50] [--workers 8] [--reuse]
     -> data/results/level2_impute_realistic.csv (+ .json), level2_impute_realistic_oracle.csv,
        level2_impute_realistic.npz and report/figures/level2_impute_realistic.pdf

The designs of level2_impute have 300 stocks, 5 baseline and 8 additional features. Here the panel has
500 stocks, 45 baseline and 26 additional features, as the real data: most features are pure noise, the
return-relevant loadings are spread over 10 baseline and 6 additional features and are smaller (a weaker Z),
and 30% of the additional values are missing. Z's payoff still varies with the hidden persistent state
(signal_vol = 1). Two designs: Z independent of B (control) and Z linked to B both linearly (corr_zb = 0.3)
and non-linearly (corr_zb_nonlinear = 0.5), as analyst variables are related to price-based ones. The
network is wider (two layers of 64 units) for 45 inputs and 26 outputs. Same methods and scoring as
level2_impute; the designs of level2_impute are not rerun.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from impute_z import MLP, LinearImputer, imputed_predictor
from level2 import SINGLE_THREAD, _environment, add_months, oracle_theta
from level2_impute import METHODS, plot, run_study
from level2_outside import summaries
from pipeline import by_month, run
from synthetic import PanelParams, simulate_panel

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
OUTSIDE = 400
HIDDEN = (64, 64)
# A panel takes about 6 minutes on one core (2.4 GB), so theta* uses 20 long panels instead of 40:
# se(theta*) stays below a tenth of the preview se (level2.oracle_theta, `ratio` = 0.09).
ORACLE_PANELS = 20
REALISTIC = {
    'n_stocks': 500, 'n_baseline': 45, 'n_additional': 26, 'missing_additional': 0.3, 'signal_vol': 1.0,
    'baseline_loadings': (0.0015, -0.0015, 0.001, -0.001, 0.001, -0.001, 0.0007, -0.0007, 0.0007, -0.0007),
    'additional_loadings': (0.0015, -0.0015, 0.001, -0.001, 0.001, -0.001),
}
DESIGNS = {
    'realistic_no_link': PanelParams(**REALISTIC),
    'realistic_link': PanelParams(**REALISTIC, corr_zb=0.3, corr_zb_nonlinear=0.5),
}


def replication(params, settings, outside, seed):
    """As level2_impute.replication, with the wider network."""
    params = PanelParams(**{**params.to_dict(), 'start': add_months(settings.preview_start, -outside),
                            'end': settings.preview_end})
    panel, baseline, additional = simulate_panel(params, seed)
    y = run(by_month(panel, baseline, additional), settings).y.to_numpy()
    f_linear = imputed_predictor(panel, baseline, additional, settings, LinearImputer()).to_numpy()
    f_mlp = imputed_predictor(panel, baseline, additional, settings, MLP(hidden=HIDDEN, seed=seed)).to_numpy()
    total = len(f_mlp)
    timeline = np.full(total, np.nan)
    timeline[-len(y):] = y
    return timeline, summaries(panel)[-total:], f_linear, f_mlp


def _job(args):
    return replication(*args)


def replications(params, settings, outside, seeds, workers=None):
    jobs = [(params, settings, outside, int(seed)) for seed in seeds]
    if workers == 1:
        out = [_job(job) for job in jobs]
    else:
        with _environment(SINGLE_THREAD), ProcessPoolExecutor(workers) as pool:
            out = list(pool.map(_job, jobs))
    return tuple(np.array(part) for part in zip(*out))


def oracle_thetas(designs, settings, workers=None, path=RESULTS / 'level2_impute_realistic_oracle.csv'):
    """theta* per design from level2.oracle_theta with ORACLE_PANELS long panels, cached in `path`."""
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    known = set(table.design) if len(table) else set()
    for name, params in designs.items():
        if name not in known:
            row = {'design': name, **oracle_theta(params, settings, n_panels=ORACLE_PANELS, workers=workers)}
            table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
            print(f"oracle {name}: theta* = {row['theta']:.5f} (se {row['se']:.5f})", flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False)
    return dict(zip(table.design, table.theta, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=50, help='synthetic panels per design')
    parser.add_argument('--outside', type=int, default=OUTSIDE, help='outside months before the preview')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--reuse', action='store_true', help='rescore the timelines saved by an earlier run')
    args = parser.parse_args()
    settings = Settings()
    thetas = oracle_thetas(DESIGNS, settings, args.workers)
    saved = RESULTS / 'level2_impute_realistic.npz'
    parts = ('y', 'x', 'f_linear', 'f_mlp')

    if args.reuse:
        with np.load(saved) as arrays:
            stored = {name: tuple(arrays[f'{name}_{part}'] for part in parts) for name in DESIGNS}
    else:
        stored = {name: replications(params, settings, args.outside, range(args.reps), args.workers)
                  for name, params in DESIGNS.items()}
        np.savez_compressed(saved, **{f'{name}_{part}': arr for name, arrays in stored.items()
                                      for part, arr in zip(parts, arrays)})
    results, _ = run_study(DESIGNS, settings, thetas, stored=stored)
    out = RESULTS / 'level2_impute_realistic.csv'
    results.to_csv(out, index=False)
    meta = {'reps': args.reps, 'outside': args.outside, 'hidden': HIDDEN, 'settings': settings.to_dict(),
            'theta': thetas, 'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    plot(results, ROOT / 'report' / 'figures' / 'level2_impute_realistic.pdf')

    print((100 * results.pivot_table(index='design', columns='method', values='coverage', sort=False)[METHODS])
          .round(1).to_string())
    widths = results.pivot_table(index='design', columns='method', values='mean_width', sort=False)[METHODS]
    print(widths.div(widths['oracle'], axis=0).round(2).to_string())
    print(results[results.method.isin(['ppi++_summary', 'ppi++_linear', 'ppi++_mlp'])]
          [['design', 'method', 'mean_lambda', 'corr_f_y', 'mlp_bias']].round(4).to_string(index=False))
    print(f'Saved {out.relative_to(ROOT)} and report/figures/level2_impute_realistic.pdf')


if __name__ == '__main__':
    main()
