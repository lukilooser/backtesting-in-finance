"""Part 4 at Level 2 with a stock-level predictor: impute Z from B (linear or neural network), then PPI++.

Run: pixi run python scripts/level2_impute.py [--reps 200] [--outside 400] [--workers N] [--reuse]
     -> data/results/level2_impute.csv (+ .json), data/results/level2_impute_oracle.csv,
        the simulated timelines in data/results/level2_impute.npz and report/figures/level2_impute.pdf

Each replication simulates one synthetic panel that starts `outside` months before the preview. The
pipeline runs on the preview (Part 0 settings) and gives Y_t on the n evaluation dates. Three predictors
of Y_t are built on every date after the first training window (the timeline of the study):
  * 'summary': the Part 4 predictor of level2_outside (cross-fitted OLS of Y_t on two market summaries);
  * 'linear' and 'mlp': impute_z.imputed_predictor with a linear model or a neural network for Z given B,
    fitted on the preview stock-months; Y_t is not used.
Designs: Z's payoff varies with a hidden persistent state (signal_vol = 1, as in level2_outside's
hidden_state, where the summaries cannot help), and Z is linked to B not at all, linearly, or non-linearly.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from coverage import FINAL, score
from impute_z import MLP, LinearImputer, imputed_predictor
from inference import (
    _normal_interval,
    ewc_ci,
    hac_ci,
    known_variance_ci,
    naive_ci,
    newey_west_lag,
    self_normalised_ci,
)
from level2 import SINGLE_THREAD, _environment, add_months, oracle_theta
from level2_outside import summaries
from outside_data import cross_fit, ppi_lambda, ppi_plus_ci
from pipeline import by_month, run
from synthetic import PanelParams, simulate_panel

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
OUTSIDE = 400
DESIGNS = {
    'no_link': PanelParams(signal_vol=1.0),                               # control: B says nothing on Z
    'linear_link': PanelParams(signal_vol=1.0, corr_zb=0.7),              # Z partly a linear function of B
    'nonlinear_link': PanelParams(signal_vol=1.0, corr_zb_nonlinear=0.7),  # Z partly a non-linear function of B
}
PREDICTORS = ('summary', 'linear', 'mlp')
METHODS = ['naive', 'hac', 'ewc', 'sn', 'ppi++_summary', 'ppi++_linear', 'ppi++_mlp', 'ppi++_mlp_sn',
           'ppi++_mlp_ewc', 'oracle', 'ppi++_mlp_oracle']


def replication(params, settings, outside, seed):
    """One panel: y on the timeline (NaN before the evaluation dates), X_t summaries and the two imputed
    predictors, all on the N = outside + preview months - window dates where f is defined."""
    params = PanelParams(**{**params.to_dict(), 'start': add_months(settings.preview_start, -outside),
                            'end': settings.preview_end})
    panel, baseline, additional = simulate_panel(params, seed)
    y = run(by_month(panel, baseline, additional), settings).y.to_numpy()
    f_linear = imputed_predictor(panel, baseline, additional, settings, LinearImputer()).to_numpy()
    f_mlp = imputed_predictor(panel, baseline, additional, settings, MLP(seed=seed)).to_numpy()
    total = len(f_mlp)
    timeline = np.full(total, np.nan)
    timeline[-len(y):] = y
    return timeline, summaries(panel)[-total:], f_linear, f_mlp


def _job(args):
    return replication(*args)


def replications(params, settings, outside, seeds, workers=None):
    """replication() for every seed, stacked: y (R, N), x (R, N, 2), f_linear (R, N), f_mlp (R, N)."""
    jobs = [(params, settings, outside, int(seed)) for seed in seeds]
    if workers == 1:
        out = [_job(job) for job in jobs]
    else:
        with _environment(SINGLE_THREAD), ProcessPoolExecutor(workers) as pool:
            out = list(pool.map(_job, jobs))
    return tuple(np.array(part) for part in zip(*out))


def methods(n, sd_ybar, sd_ppi, ewc_terms):
    """{name: (k, function series -> Interval)}; a series is (y, f_summary, f_linear, f_mlp) on the timeline."""
    k = newey_west_lag(n)

    def preview(s):
        return s[0][np.isfinite(s[0])]

    return {
        'naive': (None, lambda s, level, sided: naive_ci(preview(s), level=level, sided=sided)),
        'hac': (k, lambda s, level, sided: hac_ci(preview(s), k=k, level=level, sided=sided)),
        'ewc': (ewc_terms, lambda s, level, sided: ewc_ci(preview(s), df=ewc_terms, level=level, sided=sided)),
        'sn': (None, lambda s, level, sided: self_normalised_ci(preview(s), level=level, sided=sided)),
        'ppi++_summary': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[1], k=k, level=level, sided=sided)),
        'ppi++_linear': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[2], k=k, level=level, sided=sided)),
        'ppi++_mlp': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[3], k=k, level=level, sided=sided)),
        'ppi++_mlp_sn': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[3], k=k, level=level, sided=sided, self_normalised=True)),
        'ppi++_mlp_ewc': (ewc_terms, lambda s, level, sided: ppi_plus_ci(s[0], s[3], k=k, level=level, sided=sided, ewc_terms=ewc_terms)),
        'oracle': (None, lambda s, level, sided: known_variance_ci(preview(s), n * sd_ybar ** 2, level=level, sided=sided)),
        'ppi++_mlp_oracle': (k, lambda s, level, sided: _normal_interval(ppi_plus_ci(s[0], s[3], k=k).estimate, sd_ppi,
                                                                   level, sided)),
    }


def score_design(ys, xs, f_linear, f_mlp, theta, settings, level=FINAL.confidence):
    """Score every method on the stored timelines of one design against theta, with predictor diagnostics."""
    n = int(np.isfinite(ys[0]).sum())
    k = newey_west_lag(n)
    data = [(y, cross_fit(y, x), fl, fm) for y, x, fl, fm in zip(ys, xs, f_linear, f_mlp)]
    preview_means = np.array([y[np.isfinite(y)].mean() for y in ys])
    sd_ppi = np.std([ppi_plus_ci(s[0], s[3], k=k).estimate for s in data], ddof=1)
    table = score(data, theta, methods(n, preview_means.std(ddof=1), sd_ppi, settings.ewc_terms), level)
    table['mean_lambda'] = np.nan
    table['corr_f_y'] = np.nan
    for column, name in enumerate(PREDICTORS, start=1):
        rows = table.method.str.startswith(f'ppi++_{name}')
        table.loc[rows, 'mean_lambda'] = np.mean([ppi_lambda(s[0], s[column], k) for s in data])
        table.loc[rows, 'corr_f_y'] = np.mean([np.corrcoef(s[0][np.isfinite(s[0])],
                                                           s[column][np.isfinite(s[0])])[0, 1] for s in data])
    bias = np.mean([ppi_plus_ci(s[0], s[3], k=k).estimate for s in data]) - theta
    return table.assign(sd_ybar=preview_means.std(ddof=1), mlp_bias=bias, n=n, m=ys.shape[1] - n)


def run_study(designs, settings, thetas, n_rep=200, outside=OUTSIDE, workers=None, stored=None):
    """Score every method on n_rep replications per design. Returns (results, {design: arrays})."""
    stored = {} if stored is None else dict(stored)
    tables = []
    for name, params in designs.items():
        if name not in stored:
            stored[name] = replications(params, settings, outside, range(n_rep), workers)
        tables.append(score_design(*stored[name], thetas[name], settings).assign(design=name))
    columns = ['design', 'n', 'm', 'method', 'coverage', 'mc_se', 'margin', 'mean_lambda', 'corr_f_y',
               'sd_ybar', 'mlp_bias', 'buy', 'false_buy', 'mde']
    return pd.concat(tables, ignore_index=True)[columns], stored


def oracle_thetas(designs, settings, workers=None, path=RESULTS / 'level2_impute_oracle.csv'):
    """theta* per design from level2.oracle_theta, cached in `path` (computed only when missing)."""
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    known = set(table.design) if len(table) else set()
    for name, params in designs.items():
        if name not in known:
            row = {'design': name, **oracle_theta(params, settings, workers=workers)}
            table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
            print(f"oracle {name}: theta* = {row['theta']:.5f} (se {row['se']:.5f})", flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False)
    return dict(zip(table.design, table.theta, strict=True))


def plot(results, path, level=FINAL.confidence):
    """Coverage (top) and width relative to the oracle (bottom) per method, one column per design."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colours = {'naive': '#c9c8c2', 'hac': '#a8a7a0', 'ewc': '#6b6a64', 'sn': '#3d3c38',
               'ppi++_summary': '#86b6ef', 'ppi++_linear': '#e5813a', 'ppi++_mlp': '#1c5cab',
               'ppi++_mlp_sn': '#8a3fb5', 'ppi++_mlp_ewc': '#008300', 'oracle': '#1a1a19', 'ppi++_mlp_oracle': '#0b2d5a'}
    ink, muted, grid = '#1a1a19', '#6b6a64', '#e4e3de'
    designs = list(dict.fromkeys(results.design))
    fig, axes = plt.subplots(2, len(designs), figsize=(7.5, 4.6), sharey='row', squeeze=False)
    for col, design in enumerate(designs):
        cell = results[results.design == design].set_index('method').reindex(METHODS)
        ratio = cell.margin / cell.margin['oracle']
        for ax, values, reference in ((axes[0, col], 100 * cell.coverage, 100 * level), (axes[1, col], ratio, 1)):
            ax.bar(range(len(METHODS)), values, color=[colours[m] for m in METHODS], width=0.7)
            ax.axhline(reference, color=muted, lw=1, ls='--')
            ax.set_xticks(range(len(METHODS)), METHODS, rotation=60, fontsize=6.5, color=muted)
            ax.tick_params(axis='y', labelsize=7, colors=muted)
            ax.grid(axis='y', color=grid, lw=0.8)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            for side in ('left', 'bottom'):
                ax.spines[side].set_color(grid)
        axes[0, col].set_title(design.replace('_', ' '), fontsize=9, color=ink)
    axes[0, 0].set_ylabel('coverage (%)', fontsize=8, color=ink)
    axes[1, 0].set_ylabel('margin / oracle margin', fontsize=8, color=ink)
    fig.text(0.5, 0.005, 'grey: Y_t only; light blue: summaries; orange: linear imputation; blue, purple, green: '
             'network imputation (HAC, self-normalised, EWC variance);\nblack, navy: true sd. One-sided 90% bounds; dashed: 90% (top), oracle margin (bottom)',
             ha='center', fontsize=6.5, color=muted)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=200, help='synthetic panels per design')
    parser.add_argument('--outside', type=int, default=OUTSIDE, help='outside months before the preview')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--reuse', action='store_true', help='rescore the timelines saved by an earlier run')
    args = parser.parse_args()
    settings = Settings()
    thetas = oracle_thetas(DESIGNS, settings, args.workers)
    saved = RESULTS / 'level2_impute.npz'
    parts = ('y', 'x', 'f_linear', 'f_mlp')

    stored = None
    if args.reuse:
        with np.load(saved) as arrays:
            stored = {name: tuple(arrays[f'{name}_{part}'] for part in parts) for name in DESIGNS}
    results, stored = run_study(DESIGNS, settings, thetas, args.reps, args.outside, args.workers, stored)
    np.savez_compressed(saved, **{f'{name}_{part}': arr for name, arrays in stored.items()
                                  for part, arr in zip(parts, arrays)})
    out = RESULTS / 'level2_impute.csv'
    results.to_csv(out, index=False)
    meta = {'reps': args.reps, 'outside': args.outside, 'settings': settings.to_dict(), 'theta': thetas,
            'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    plot(results, ROOT / 'report' / 'figures' / 'level2_impute.pdf')

    print((100 * results.pivot_table(index='design', columns='method', values='coverage', sort=False)[METHODS])
          .round(1).to_string())
    widths = results.pivot_table(index='design', columns='method', values='margin', sort=False)[METHODS]
    print(widths.div(widths['oracle'], axis=0).round(2).to_string())
    print(results[results.method.isin(['ppi++_summary', 'ppi++_linear', 'ppi++_mlp'])]
          [['design', 'method', 'mean_lambda', 'corr_f_y', 'mlp_bias']].round(4).to_string(index=False))
    print(f'Saved {out.relative_to(ROOT)} and report/figures/level2_impute.pdf')


if __name__ == '__main__':
    main()
