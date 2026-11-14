"""Level 1 coverage study: how often does each interval contain the true theta? (notes, Section "Level 1")

Run: pixi run python scripts/coverage.py [--reps 2000] [--seed 0]
     -> data/results/coverage_level1.csv (+ .json with the designs) and report/figures/coverage_level1.pdf
In code: coverage(YParams(phi=0.6), n=100, n_rep=500)   ->  one row per interval method
         score(y, theta, methods)   ->  the same table for any series y with known mean (Level 2)

For every design and sample size n, simulate n_rep series with simulate_y, compute every interval
on each series and report the share of intervals containing theta (coverage, target 95%), its
Monte Carlo standard error and the mean width. All methods see the same simulated series.
"""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from inference import hac_ci, known_variance_ci, naive_ci, newey_west_lag
from simulate_y import YParams, simulate_y

ROOT = Path(__file__).resolve().parents[1]

# Dependence designs, from the easy i.i.d. case to the full Level 1 simulator (notes, Section "Level 1").
# Each one switches on one more ingredient, so a drop in coverage can be traced to its cause.
DESIGNS = {
    'iid': YParams(phi=0.0, vol_ratio=1.0, tail_df=None),   # Section 2.2.1: the naive interval is exact
    'ar': YParams(vol_ratio=1.0, tail_df=None),             # + AR(1) with phi = 0.3
    'ar_tails': YParams(vol_ratio=1.0),                     # + Student-t(5) shocks
    'full': YParams(),                                      # + persistent volatility regimes (default)
    'strong_ar': YParams(phi=0.6),                          # full design with stronger dependence
}
SAMPLE_SIZES = (50, 100, 180, 200)   # 180 = our real preview (240 months minus a 60-month window)
LAGS = (1, 2, 4, 8)                  # fixed HAC bandwidths k, next to the rule of thumb


def methods(params, n, lags=LAGS):
    """Interval methods compared, as {name: (k, function y -> Interval)}; k is the HAC bandwidth."""
    out = {'naive': (None, naive_ci)}
    for k in lags:
        if k < n:
            out[f'hac_k{k}'] = (k, partial(hac_ci, k=k))
    rule = newey_west_lag(n)
    out['hac_rule'] = (rule, partial(hac_ci, k=rule))
    # Benchmark with the true long-run variance: the best HAC could do if it estimated Omega exactly.
    out['oracle'] = (None, partial(known_variance_ci, omega=params.long_run_variance))
    return out


def score(y, theta, methods, level=0.95):
    """Score every interval method on the series y (array n_rep x n) whose true mean is theta.

    Works for any source of series: the Level 1 simulator here, the pipeline run on fresh synthetic
    panels in Level 2. `methods` is {name: (k, function y -> Interval)} as returned by methods().
    Besides coverage, its Monte Carlo se and the mean width, it reports the decision each interval
    implies: buy (interval above 0), don't buy (below 0), and wrong call (a decision whose sign
    contradicts theta). Undecided intervals are neither.
    """
    rows = []
    for name, (k, method) in methods.items():
        low, high = np.array([method(series, level=level)[2:] for series in y]).T
        rate = ((low <= theta) & (theta <= high)).mean()
        buy, dont_buy = low > 0, high < 0
        wrong = (buy & (theta <= 0)) | (dont_buy & (theta >= 0))
        rows.append({'method': name, 'k': k, 'coverage': rate,
                     'mc_se': np.sqrt(rate * (1 - rate) / len(y)),
                     'mean_width': (high - low).mean(),
                     'buy': buy.mean(), 'dont_buy': dont_buy.mean(), 'wrong_call': wrong.mean()})
    return pd.DataFrame(rows)


def coverage(params, n, n_rep=2000, seed=0, level=0.95, lags=LAGS):
    """score() on n_rep series from the Level 1 simulator, with every method of methods()."""
    return score(simulate_y(params, n, n_rep, seed), params.theta, methods(params, n, lags), level)


def run_study(designs=None, sample_sizes=SAMPLE_SIZES, n_rep=2000, seed=0):
    """coverage() for every design and n. The same seed everywhere gives common random numbers."""
    designs = DESIGNS if designs is None else designs
    tables = [coverage(params, n, n_rep, seed).assign(design=name, n=n)
              for name, params in designs.items() for n in sample_sizes]
    columns = ['design', 'n', 'method', 'k', 'coverage', 'mc_se', 'mean_width', 'buy', 'dont_buy', 'wrong_call']
    return pd.concat(tables, ignore_index=True)[columns]


def plot(results, path, level=0.95):
    """Small multiples, one panel per design: coverage of each method, one line per n."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    order = ['naive', 'hac_k1', 'hac_k2', 'hac_k4', 'hac_k8', 'oracle']
    labels = ['naive', 'k=1', 'k=2', 'k=4', 'k=8', 'oracle']
    # Ordinal blue ramp (light -> dark = small -> large n), plus a marker per n so that
    # identity never relies on colour alone.
    colours = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b']
    markers = ['o', 's', '^', 'D']
    ink, muted, grid = '#1a1a19', '#6b6a64', '#e4e3de'

    designs = list(dict.fromkeys(results.design))
    n_cols = 3
    n_rows = -(-(len(designs) + 1) // n_cols)  # one spare cell for the legend
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5, 2.3 * n_rows), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, design in zip(axes, designs):
        ax.axhline(100 * level, color=muted, lw=1, ls='--', zorder=1)
        for n, colour, marker in zip(sorted(results.n.unique()), colours, markers):
            cell = results[(results.design == design) & (results.n == n)].set_index('method')
            cell = cell.reindex([m for m in order if m in cell.index])
            x = [order.index(m) for m in cell.index]
            ax.plot(x, 100 * cell.coverage, color=colour, lw=2, marker=marker, ms=5,
                    mec='white', mew=1, label=f'n = {n}', zorder=2)
        ax.set_title(design, fontsize=10, color=ink)
        ax.set_xticks(range(len(order)), labels, rotation=45, fontsize=7, color=muted)
        ax.tick_params(axis='y', labelsize=7, colors=muted)
        ax.grid(axis='y', color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(grid)
    for ax in axes[::n_cols]:
        ax.set_ylabel('coverage (%)', fontsize=8, color=ink)
    # Spare cells: the first holds the legend, any others stay empty.
    handles, names = axes[0].get_legend_handles_labels()
    for ax in axes[len(designs):]:
        ax.axis('off')
    axes[len(designs)].legend(handles, names, fontsize=8, frameon=False, loc='center',
                              title='dashed: nominal 95%', title_fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=2000, help='replications per design and n')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    results = run_study(n_rep=args.reps, seed=args.seed)
    out = ROOT / 'data' / 'results' / 'coverage_level1.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    meta = {'reps': args.reps, 'seed': args.seed, 'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    plot(results, ROOT / 'report' / 'figures' / 'coverage_level1.pdf')

    table = results.pivot_table(index=['design', 'n'], columns='method', values='coverage', sort=False)
    print((100 * table).round(1).to_string())
    print(f'Saved {out.relative_to(ROOT)} and report/figures/coverage_level1.pdf '
          f'(Monte Carlo se of a 95% coverage: {100 * np.sqrt(0.95 * 0.05 / args.reps):.1f} points)')


if __name__ == '__main__':
    main()
