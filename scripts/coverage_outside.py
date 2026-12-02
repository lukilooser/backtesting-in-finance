"""Part 4, step 3: coverage and width of the intervals that use outside data, at equal preview budget.

Run: pixi run python scripts/coverage_outside.py [--reps 1000] [--seed 0]
     -> data/results/coverage_outside.csv (+ .json with the designs) and
        report/figures/coverage_outside.pdf (one row of panels per persistence of X_t, n = 180)
In code: coverage_outside(XYParams(r2=0.6), n=180, m=400, n_rep=200)   ->  one row per method

Every method sees the same n preview dates. The Y_t-only methods (HAC, bootstrap) use them for the
interval; the others also use them, and only them, to fit the predictor of Y_t (cross-fitting inside
the preview), plus the summaries X_t of the m outside dates. So the comparison is at equal preview
budget. Scoring reuses coverage.score: the columns are those of the Level 1 study, plus the mean
tuned lambda of PPI++.
"""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from coverage import FINAL, WORKERS, score
from inference import bootstrap_ci, hac_ci, newey_west_lag, self_normalised_ci
from outside_data import (
    SELF_NORMALISED_FOLDS,
    cross_fit,
    lynch_wachter_ci,
    polynomial_fit,
    ppi_ci,
    ppi_lambda,
    ppi_plus_ci,
)
from simulate_xy import XYParams, simulate_xy

ROOT = Path(__file__).resolve().parents[1]

# How X_t predicts Y_t: not at all, linearly, or only through x^2 (invisible to linear methods).
# e_t is the full Level 1 design (AR(1) 0.3, regimes, t_5) in every case. (Not named 'null':
# pandas.read_csv would read that design name back as a missing value.)
DESIGNS = {
    'no_signal': XYParams(r2=0.0),
    'linear_0.3': XYParams(r2=0.3),
    'linear_0.6': XYParams(r2=0.6),
    'quadratic_0.3': XYParams(r2=0.3, nonlinear=1.0),
    'quadratic_0.6': XYParams(r2=0.6, nonlinear=1.0),
}
PERSISTENCE = (0.0, 0.9)        # AR coefficient of X_t: i.i.d. summaries, or a persistent market state
OUTSIDE = (100, 400, 1000)      # outside dates m
SAMPLE_SIZES = (50, 100, 180)   # preview dates n; 180 = our current preview
METHODS = ['hac', 'boot', 'sn', 'lw', 'ppi', 'ppi++', 'ppi++_poly', 'ppi++_sn']


def simulate_series(params, n, m, n_rep, seed):
    """n_rep tuples (y, x, f_linear, f_poly, f_linear_sn): the data and the cross-fitted predictions of
    Y_t (5 folds; f_linear_sn with SELF_NORMALISED_FOLDS folds, for the self-normalised PPI++)."""
    ys, xs = simulate_xy(params, n=n, m=m, n_series=n_rep, seed=seed)
    poly = polynomial_fit(degree=3)
    folds = min(SELF_NORMALISED_FOLDS, n)
    return [(y, x, cross_fit(y, x), cross_fit(y, x, poly), cross_fit(y, x, n_folds=folds))
            for y, x in zip(ys, xs)]


def methods(n):
    """{name: (k, function series -> Interval)} for score(); every method uses the HAC rule k for n
    (the self-normalised ones only to tune lambda: 'sn' is Clement's Y_t-only interval)."""
    k = newey_west_lag(n)

    def preview(s):
        return s[0][np.isfinite(s[0])]

    return {
        'hac': (k, lambda s, level, sided: hac_ci(preview(s), k=k, level=level, sided=sided)),
        'boot': (k, lambda s, level, sided: bootstrap_ci(preview(s), k=k, level=level, sided=sided)),
        'sn': (None, lambda s, level, sided: self_normalised_ci(preview(s), level=level, sided=sided)),
        'lw': (k, lambda s, level, sided: lynch_wachter_ci(s[0], s[1], k=k, level=level, sided=sided)),
        'ppi': (k, lambda s, level, sided: ppi_ci(s[0], s[2], lam=1.0, k=k, level=level, sided=sided)),
        'ppi++': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[2], k=k, level=level, sided=sided)),
        'ppi++_poly': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[3], k=k, level=level, sided=sided)),
        'ppi++_sn': (k, lambda s, level, sided: ppi_plus_ci(s[0], s[4], k=k, level=level, sided=sided, self_normalised=True)),
    }


def coverage_outside(params, n, m, n_rep=1000, seed=0, level=FINAL.confidence):
    """score() of every method on n_rep simulated timelines, plus the mean tuned lambda of PPI++."""
    data = simulate_series(params, n, m, n_rep, seed)
    table = score(data, params.theta, methods(n), level)
    k = newey_west_lag(n)
    table['mean_lambda'] = np.nan
    for name, column in (('ppi++', 2), ('ppi++_poly', 3), ('ppi++_sn', 4)):
        table.loc[table.method == name, 'mean_lambda'] = np.mean([ppi_lambda(s[0], s[column], k) for s in data])
    return table


def _cell(job):
    name, params, x_ar, m, n, n_rep, seed = job
    return coverage_outside(replace(params, x_ar=x_ar), n, m, n_rep, seed).assign(design=name, x_ar=x_ar, m=m, n=n)


def run_study(designs=None, persistence=PERSISTENCE, outside=OUTSIDE, sample_sizes=SAMPLE_SIZES,
              n_rep=1000, seed=0, workers=1):
    """coverage_outside() over the grid. The same seed everywhere gives common random numbers. Cells run
    on `workers` processes (None: one per core); the results do not depend on it."""
    designs = DESIGNS if designs is None else designs
    jobs = [(name, params, x_ar, m, n, n_rep, seed) for name, params in designs.items() for x_ar in persistence
            for m in outside for n in sample_sizes]
    if workers == 1:
        tables = [_cell(job) for job in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as pool:
            tables = list(pool.map(_cell, jobs))
    columns = ['design', 'x_ar', 'm', 'n', 'method', 'k', 'coverage', 'mc_se', 'margin', 'mean_lambda',
               'buy', 'false_buy', 'mde']
    return pd.concat(tables, ignore_index=True)[columns]


def plot(results, path, n=180, level=FINAL.confidence):
    """Panels: one column per design, two rows per persistence of X_t (coverage, then width relative
    to HAC); x-axis: outside dates m; one line per method. Only the preview length n is shown."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    style = {   # Y_t-only baselines in grey, outside-data methods in colour; a marker per method
        'hac': ('#6b6a64', 'o', '--'), 'boot': ('#a8a7a0', 's', '--'), 'sn': ('#1a1a19', 'x', ':'),
        'lw': ('#86b6ef', '^', '-'), 'ppi': ('#3987e5', 'v', '-'), 'ppi++': ('#0d366b', 'D', '-'),
        'ppi++_poly': ('#e5813a', 'P', '-'), 'ppi++_sn': ('#8a3fb5', 'X', '-'),
    }
    ink, muted, grid = '#1a1a19', '#6b6a64', '#e4e3de'
    results = results[results.n == n]
    designs = list(dict.fromkeys(results.design))
    persistence = sorted(results.x_ar.unique())
    outside = sorted(results.m.unique())
    fig, axes = plt.subplots(2 * len(persistence), len(designs), figsize=(7.5, 2.0 * 2 * len(persistence)),
                             sharex=True, sharey='row', squeeze=False)
    for row, x_ar in enumerate(persistence):
        for col, design in enumerate(designs):
            cell = results[(results.design == design) & (results.x_ar == x_ar)]
            hac = cell[cell.method == 'hac'].set_index('m').margin
            top, bottom = axes[2 * row, col], axes[2 * row + 1, col]
            top.axhline(100 * level, color=muted, lw=1, ls='--', zorder=1)
            bottom.axhline(1, color=muted, lw=1, ls='--', zorder=1)
            for method, (colour, marker, line) in style.items():
                rows = cell[cell.method == method].set_index('m').reindex(outside)
                kwargs = {'color': colour, 'marker': marker, 'ls': line, 'lw': 1.6, 'ms': 4, 'mec': 'white',
                          'mew': 0.8, 'label': method, 'zorder': 2}
                top.plot(range(len(outside)), 100 * rows.coverage, **kwargs)
                bottom.plot(range(len(outside)), rows.margin / hac.reindex(outside), **kwargs)
            if row == 0:
                top.set_title(design.replace('_', ' '), fontsize=9, color=ink)
            for ax in (top, bottom):
                ax.set_xticks(range(len(outside)), [str(m) for m in outside], fontsize=7, color=muted)
                ax.tick_params(axis='y', labelsize=7, colors=muted)
                ax.grid(axis='y', color=grid, lw=0.8)
                ax.set_axisbelow(True)
                for side in ('top', 'right'):
                    ax.spines[side].set_visible(False)
                for side in ('left', 'bottom'):
                    ax.spines[side].set_color(grid)
        axes[2 * row, 0].set_ylabel(f'coverage (%)\nx_ar = {x_ar}', fontsize=7, color=ink)
        axes[2 * row + 1, 0].set_ylabel(f'margin / HAC\nx_ar = {x_ar}', fontsize=7, color=ink)
    for ax in axes[-1]:
        ax.set_xlabel('outside dates m', fontsize=7, color=ink)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, fontsize=7, frameon=False, loc='lower center', ncol=len(names),
               title=f'n = {n} preview dates; one-sided {100 * level:.0f}% lower bounds; dashed: nominal (coverage), HAC margin (margin)',
               title_fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=1000, help='replications per cell')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    results = run_study(n_rep=args.reps, seed=args.seed, workers=WORKERS if WORKERS > 1 else None)
    out = ROOT / 'data' / 'results' / 'coverage_outside.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    meta = {'reps': args.reps, 'seed': args.seed, 'persistence': list(PERSISTENCE), 'outside': list(OUTSIDE),
            'sample_sizes': list(SAMPLE_SIZES), 'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    plot(results, ROOT / 'report' / 'figures' / 'coverage_outside.pdf')

    table = results.pivot_table(index=['design', 'x_ar', 'm', 'n'], columns='method', values='coverage',
                                sort=False)[METHODS]
    print((100 * table).round(1).to_string())
    print(f'Saved {out.relative_to(ROOT)} and report/figures/coverage_outside.pdf '
          f'(Monte Carlo se of a 90% coverage: {100 * np.sqrt(0.9 * 0.1 / args.reps):.1f} points)')


if __name__ == '__main__':
    main()
