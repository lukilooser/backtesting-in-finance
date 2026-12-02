"""Part 4 at Level 2: do outside-data intervals help on the pipeline's own Y_t?

Run: pixi run python scripts/level2_outside.py [--reps 500] [--outside 400] [--workers N] [--reuse]
     -> data/results/level2_outside.csv (+ .json), data/results/level2_outside_oracle.csv,
        the simulated timelines in data/results/level2_outside.npz and report/figures/level2_outside.pdf
In code: run_study(DESIGNS, Settings(), {name: theta}, n_rep=50, outside=400)

Each replication simulates one synthetic panel that starts `outside` months before the preview. The
pipeline runs on the preview only (Part 0 settings), giving Y_t on the n evaluation dates. Baseline
summaries X_t are computed on every formation month from the stock returns alone (no Z): the size of
the month's market move and its 12-month root mean square. The timeline of a replication is the
outside months, then the l training months of the preview (X but no Y_t), then the n evaluation dates.
Designs: Z's payoff depends on a hidden state (signal_vol; nothing observable predicts Y_t) or on the
market's volatility regime (signal_regime; i.i.d. or persistent regimes), which X_t can reveal.
theta* comes from level2.oracle_theta (cached). Two infeasible benchmarks use spreads across replications:
'oracle' is Y_bar +/- z sd(Y_bar) and 'ppi++_oracle' is the PPI++ estimate +/- z times its own sd, i.e.
what the outside data could give if the long-run variance were known.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from coverage import FINAL, score
from inference import (
    _normal_interval,
    bootstrap_ci,
    ewc_ci,
    hac_ci,
    known_variance_ci,
    naive_ci,
    newey_west_lag,
    self_normalised_ci,
)
from level2 import SINGLE_THREAD, _environment, add_months, oracle_theta
from outside_data import (
    SELF_NORMALISED_FOLDS,
    cross_fit,
    lynch_wachter_ci,
    polynomial_fit,
    ppi_lambda,
    ppi_plus_ci,
)
from pipeline import by_month, run
from synthetic import PanelParams, simulate_panel

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
OUTSIDE = 400   # outside months before the preview (about the 1963-1999 history of the real data)
DESIGNS = {
    'hidden_state': PanelParams(signal_vol=1.0),                            # control: nothing to see
    'regime_iid': PanelParams(signal_regime=1.0),                           # observable, not persistent
    'regime_persistent': PanelParams(signal_regime=1.0, volatile_stay=0.95),  # observable and persistent
}
METHODS = ['naive', 'hac', 'boot', 'ewc', 'sn', 'lw', 'ppi++', 'ppi++_poly', 'ppi++_sn', 'ppi++_ewc', 'oracle',
           'ppi++_oracle']
EWC_TERMS = Settings().ewc_terms   # the Part 0 main interval, and the EWC variance of PPI++


def summaries(panel):
    """X_t per formation month from baseline data only: |market move - its mean| and the 12-month
    root mean square of the market move (market move = cross-sectional mean of next-month returns)."""
    market = panel.groupby('yyyymm').target_ret_1m.mean()
    move = (market - market.mean()).abs()
    rms = np.sqrt((market ** 2).rolling(12, min_periods=1).mean())
    return np.column_stack([move.to_numpy(), rms.to_numpy()])


def replication(params, settings, outside, seed):
    """One panel: (y on the timeline, NaN outside the evaluation dates; X_t on the timeline)."""
    params = PanelParams(**{**params.to_dict(), 'start': add_months(settings.preview_start, -outside),
                            'end': settings.preview_end})
    panel, baseline, additional = simulate_panel(params, seed)
    y = run(by_month(panel, baseline, additional), settings).y.to_numpy()
    x = summaries(panel)
    timeline = np.full(len(x), np.nan)
    timeline[-len(y):] = y
    return timeline, x


def _job(args):
    return replication(*args)


def replications(params, settings, outside, seeds, workers=None):
    """replication() for every seed: arrays y (R, N) and x (R, N, 2). Results do not depend on workers."""
    jobs = [(params, settings, outside, int(seed)) for seed in seeds]
    if workers == 1:
        out = [_job(job) for job in jobs]
    else:
        with _environment(SINGLE_THREAD), ProcessPoolExecutor(workers) as pool:
            out = list(pool.map(_job, jobs))
    return np.array([y for y, _ in out]), np.array([x for _, x in out])


def methods(n, sd_ybar, sd_ppi):
    """{name: (k, function series -> Interval)}; a series is (y, x, f_linear, f_poly, f_linear_sn) on the
    timeline (f_linear_sn: cross-fitted with SELF_NORMALISED_FOLDS folds, for the self-normalised PPI++).
    sd_ybar and sd_ppi are the true sds of Y_bar and of the PPI++ estimate (the two oracles)."""
    k = newey_west_lag(n)

    def preview(s):
        return s[0][np.isfinite(s[0])]

    return {
        'naive': (None, lambda s, level, sided: naive_ci(preview(s), level=level, sided=sided)),
        'hac': (k, lambda s, level, sided: hac_ci(preview(s), k=k, level=level, sided=sided)),
        'boot': (k, lambda s, level, sided: bootstrap_ci(preview(s), k=k, level=level, sided=sided)),
        'ewc': (EWC_TERMS, lambda s, level, sided: ewc_ci(preview(s), df=EWC_TERMS, level=level, sided=sided)),
        'sn': (None, lambda s, level, sided: self_normalised_ci(preview(s), level=level, sided=sided)),
        'lw': (k, lambda s, level, sided: lynch_wachter_ci(s[0], s[1], k=k, level=level, sided=sided)),
        'ppi++': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[2], k=k, level=level, sided=sided)),
        'ppi++_poly': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[3], k=k, level=level, sided=sided)),
        'ppi++_sn': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[4], k=k, level=level, sided=sided, self_normalised=True)),
        'ppi++_ewc': (EWC_TERMS, lambda s, level, sided: ppi_plus_ci(s[0], s[4], k=k, level=level, sided=sided, ewc_terms=EWC_TERMS)),
        'oracle': (None, lambda s, level, sided: known_variance_ci(preview(s), n * sd_ybar ** 2, level=level, sided=sided)),
        'ppi++_oracle': (k, lambda s, level, sided: _normal_interval(ppi_plus_ci(s[0], s[2], k=k).estimate, sd_ppi,
                                                               level, sided)),
    }


def score_design(ys, xs, theta, level=FINAL.confidence):
    """Cross-fit both predictors on every replication and score all methods against theta."""
    poly = polynomial_fit(degree=3)
    n = int(np.isfinite(ys[0]).sum())
    folds = min(SELF_NORMALISED_FOLDS, n)
    data = [(y, x, cross_fit(y, x), cross_fit(y, x, poly), cross_fit(y, x, n_folds=folds)) for y, x in zip(ys, xs)]
    preview_means = np.array([y[np.isfinite(y)].mean() for y in ys])
    k = newey_west_lag(n)
    sd_ppi = np.std([ppi_plus_ci(s[0], s[2], k=k).estimate for s in data], ddof=1)
    table = score(data, theta, methods(n, preview_means.std(ddof=1), sd_ppi), level)
    table['mean_lambda'] = np.nan
    for name, column in (('ppi++', 2), ('ppi++_poly', 3), ('ppi++_sn', 4), ('ppi++_ewc', 4)):
        table.loc[table.method == name, 'mean_lambda'] = np.mean([ppi_lambda(s[0], s[column], k) for s in data])
    return table.assign(sd_ybar=preview_means.std(ddof=1), n=n, m=ys.shape[1] - n)


def run_study(designs, settings, thetas, n_rep=500, outside=OUTSIDE, workers=None, stored=None):
    """Score every method on n_rep replications per design. `stored` optionally gives saved
    {design: (ys, xs)}. Returns (results table, {design: (ys, xs)})."""
    stored = {} if stored is None else dict(stored)
    tables = []
    for name, params in designs.items():
        if name not in stored:
            stored[name] = replications(params, settings, outside, range(n_rep), workers)
        tables.append(score_design(*stored[name], thetas[name]).assign(design=name))
    columns = ['design', 'n', 'm', 'method', 'coverage', 'mc_se', 'margin', 'mean_lambda', 'sd_ybar',
               'buy', 'false_buy', 'mde']
    return pd.concat(tables, ignore_index=True)[columns], stored


def oracle_thetas(designs, settings, workers=None, path=RESULTS / 'level2_outside_oracle.csv'):
    """theta* per design from level2.oracle_theta, cached in `path` (computed only when missing)."""
    table = pd.read_csv(path, keep_default_na=False, na_values=['']) if path.exists() else pd.DataFrame()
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

    colours = {'naive': '#c9c8c2', 'hac': '#a8a7a0', 'boot': '#6b6a64', 'sn': '#3d3c38', 'lw': '#86b6ef',
               'ppi++': '#1c5cab', 'ppi++_poly': '#e5813a', 'ppi++_sn': '#8a3fb5', 'ewc': '#898781', 'ppi++_ewc': '#008300',
               'oracle': '#1a1a19',
               'ppi++_oracle': '#0b2d5a'}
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
    fig.text(0.5, 0.005, 'grey: Y_t only; blue, orange, purple, green: outside data; black and navy: true sd (oracles). '
             'One-sided 90% lower bounds. Dashed: nominal 90% (top), oracle margin (bottom)', ha='center', fontsize=7, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=500, help='synthetic panels per design')
    parser.add_argument('--outside', type=int, default=OUTSIDE, help='outside months before the preview')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--reuse', action='store_true', help='rescore the timelines saved by an earlier run')
    args = parser.parse_args()
    settings = Settings()
    thetas = oracle_thetas(DESIGNS, settings, args.workers)
    saved = RESULTS / 'level2_outside.npz'

    stored = None
    if args.reuse:
        with np.load(saved) as arrays:
            stored = {name: (arrays[f'{name}_y'], arrays[f'{name}_x']) for name in DESIGNS}
    results, stored = run_study(DESIGNS, settings, thetas, args.reps, args.outside, args.workers, stored)
    np.savez_compressed(saved, **{f'{name}_{part}': arr for name, (ys, xs) in stored.items()
                                  for part, arr in (('y', ys), ('x', xs))})
    out = RESULTS / 'level2_outside.csv'
    results.to_csv(out, index=False)
    meta = {'reps': args.reps, 'outside': args.outside, 'settings': settings.to_dict(), 'theta': thetas,
            'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    plot(results, ROOT / 'report' / 'figures' / 'level2_outside.pdf')

    print((100 * results.pivot_table(index='design', columns='method', values='coverage', sort=False)[METHODS])
          .round(1).to_string())
    print(results[results.method == 'ppi++'][['design', 'mean_lambda', 'sd_ybar']].round(4).to_string(index=False))
    print(f'Saved {out.relative_to(ROOT)} and report/figures/level2_outside.pdf')


if __name__ == '__main__':
    main()
