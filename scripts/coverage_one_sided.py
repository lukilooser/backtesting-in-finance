"""Calibration of the one-sided lower bounds (sided='lower') of every interval method.

Run: pixi run python scripts/coverage_one_sided.py [--reps 2000]
     -> data/results/coverage_one_sided.csv and report/figures/one_sided_calibration.pdf
In code: one_sided_coverage(ys, theta, n, omega)   ->  one row per method and level

For a one-sided lower bound at level L, the target is P(lower bound <= theta) = L. Because every method
is location-equivariant, 1 - that coverage is also the false-buy rate of the rule "buy if the lower
bound is above 0" when Z is worthless (theta = 0): 20%, 10% and 5% at L = 80, 90 and 95%.
Level 1 series come from simulate_y; Level 2 series are the pipeline series saved by coverage_level2.py
(skipped if absent), scored against the oracle theta* of level2.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from compare_methods import METHODS, ORACLE, interval_functions
from coverage import DESIGNS
from simulate_y import simulate_y

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
LEVELS = (0.80, 0.90, 0.95)
LEVEL1 = [('full', 60), ('full', 180), ('strong_ar', 60), ('strong_ar', 180), ('iid', 180)]
LEVEL2 = ('iid_market', 'signal_1')
LABELS = {'full': 'L1 AR 0.3 + regimes', 'strong_ar': 'L1 AR 0.6 + regimes', 'iid': 'L1 i.i.d.',
          'iid_market': 'L2 i.i.d. market', 'signal_1': 'L2 persistent Z (s=1)'}


def one_sided_coverage(ys, theta, omega, levels=LEVELS):
    """One row per method and level: share of series whose one-sided lower bound is at most theta, its
    Monte Carlo se, and the mean margin (estimate - lower bound) relative to the oracle's margin."""
    ys = np.asarray(ys, dtype=float)
    methods = interval_functions(ys.shape[1], omega)
    rows = []
    for level in levels:
        oracle_margin = None
        for key in [m[0] for m in METHODS] + [ORACLE[0]]:
            bounds = np.array([methods[key](y, level=level, sided='lower')[:3] for y in ys])
            estimate, low = bounds[:, 0], bounds[:, 2]
            covered = (low <= theta).mean()
            margin = (estimate - low).mean()
            if key == ORACLE[0]:
                oracle_margin = margin
            rows.append({'level': level, 'method': key, 'coverage': covered,
                         'mc_se': np.sqrt(covered * (1 - covered) / len(ys)), 'margin': margin})
        for row in rows[-len(METHODS) - 1:]:
            row['margin_rel'] = row['margin'] / oracle_margin
    return pd.DataFrame(rows)


def run_study(n_rep=2000, seed=0):
    """Level 1 cells of LEVEL1 and, when their series are saved, the Level 2 designs of LEVEL2."""
    tables = []
    for design, n in LEVEL1:
        params = DESIGNS[design]
        ys = simulate_y(params, n, n_rep, seed)
        tables.append(one_sided_coverage(ys, params.theta, params.long_run_variance)
                      .assign(scenario=LABELS[design], level_of_study=1, n=n))
    stored, oracle = RESULTS / 'level2_ys.npz', RESULTS / 'level2_oracle.csv'
    if stored.exists() and oracle.exists():
        theta = pd.read_csv(oracle).set_index('design').theta
        with np.load(stored) as saved:
            for design in LEVEL2:
                if design in saved.files:
                    ys = saved[design]
                    omega = ys.shape[1] * ys.mean(axis=1).var(ddof=1)   # as the Level 2 oracle interval
                    tables.append(one_sided_coverage(ys, theta[design], omega)
                                  .assign(scenario=LABELS[design], level_of_study=2, n=ys.shape[1]))
    columns = ['scenario', 'level_of_study', 'n', 'level', 'method', 'coverage', 'mc_se', 'margin_rel']
    return pd.concat(tables, ignore_index=True)[columns]


def plot(results, path):
    """Actual against nominal one-sided coverage, one panel per scenario; the diagonal is calibration.
    Below the diagonal the method buys a worthless Z more often than its level promises."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ink, muted, grid = '#1a1a19', '#6b6a64', '#e4e3de'
    panels = list(dict.fromkeys(zip(results.scenario, results.n)))
    cols = 3
    rows = -(-(len(panels) + 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 2.5 * rows), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    nominal = 100 * np.array(LEVELS)
    for ax, (scenario, n) in zip(axes, panels):
        cell = results[(results.scenario == scenario) & (results.n == n)]
        ax.plot([75, 100], [75, 100], color=muted, ls='--', lw=1, zorder=1)
        for key, label, _, colour, marker in METHODS + [(ORACLE[0], ORACLE[1], None, ORACLE[2], '*')]:
            rows_m = cell[cell.method == key].sort_values('level')
            ax.plot(nominal, 100 * rows_m.coverage, color=colour, marker=marker, ms=5, lw=1.5,
                    mec='white', mew=0.6, label=label, zorder=3)
        ax.set_title(f'{scenario}, n = {n}', fontsize=7.5, color=ink)
        ax.set_xticks(nominal, [f'{v:.0f}%' for v in nominal], fontsize=7, color=muted)
        ax.tick_params(axis='y', labelsize=7, colors=muted)
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    ax_min = min(results.coverage.min() * 100 - 3, 75)
    for ax in axes[:len(panels)]:
        ax.set_ylim(ax_min, 100)
        ax.set_xlim(77, 98)
    for ax in axes[::cols]:
        ax.set_ylabel('actual coverage (%)', fontsize=7.5, color=ink)
    for ax in axes[len(panels) - cols:len(panels)]:
        ax.set_xlabel('one-sided level', fontsize=7.5, color=ink)
    handles, names = axes[0].get_legend_handles_labels()
    for ax in axes[len(panels):]:
        ax.axis('off')
    axes[len(panels)].legend(handles, names, fontsize=7, frameon=False, loc='center',
                             title='dashed: calibrated', title_fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=2000)
    args = parser.parse_args()
    results = run_study(args.reps)
    RESULTS.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS / 'coverage_one_sided.csv', index=False)
    plot(results, ROOT / 'report' / 'figures' / 'one_sided_calibration.pdf')
    table = results.pivot_table(index=['scenario', 'n', 'level'], columns='method', values='coverage', sort=False)
    print((100 * table).round(1).to_string())
    print('\nSaved data/results/coverage_one_sided.csv and report/figures/one_sided_calibration.pdf')


if __name__ == '__main__':
    main()
