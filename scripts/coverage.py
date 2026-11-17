"""Level 1 coverage study: how often does each interval contain the true theta? (notes, Section "Level 1")

Run: pixi run python scripts/coverage.py [--reps 2000] [--seed 0] [--no-bootstrap]
     -> data/results/coverage_level1.csv (+ .json with the designs) and report/figures/coverage_level1.pdf
        (+ report/figures/bootstrap_level1.pdf: bootstrap coverage and width by mean block length)
In code: coverage(YParams(phi=0.6), n=100, n_rep=500)   ->  one row per interval method
         coverage(YParams(), n=100, block_lengths=(2, 5))   ->  adds the block bootstrap (Part 3)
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
from inference import (
    andrews_lag,
    bootstrap_ci,
    ewc_auto_df,
    ewc_ci,
    ewc_df,
    hac_ci,
    known_variance_ci,
    naive_ci,
    newey_west_lag,
    rule_block_length,
    self_normalised_ci,
)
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
BLOCK_LENGTHS = (2, 5, 10, 20)       # mean block lengths of the bootstrap, next to the rule of thumb
EWC_DFS = (4, 8)                     # degrees of freedom of the EWC interval, next to the rule of thumb


def methods(params, n, lags=LAGS, block_lengths=(), ewc_dfs=EWC_DFS):
    """Interval methods compared, as {name: (k, function y -> Interval)}; k is the HAC bandwidth
    (for EWC: its degrees of freedom).

    The EWC interval (Part 3, Lazarus et al. 2018) comes as 'ewc_rule' with ewc_df(n) and one method per
    entry of `ewc_dfs` below n.

    Non-empty `block_lengths` adds the studentised stationary bootstrap (Part 3), one method per mean
    block length plus 'boot_rule' with rule_block_length(n). It studentises with the rule-of-thumb
    HAC bandwidth, so it differs from 'hac_rule' only by its bootstrap quantiles.
    """
    out = {'naive': (None, naive_ci)}
    for k in lags:
        if k < n:
            out[f'hac_k{k}'] = (k, partial(hac_ci, k=k))
    rule = newey_west_lag(n)
    out['hac_rule'] = (rule, partial(hac_ci, k=rule))
    # Data-driven bandwidth (Andrews 1991): k is chosen series by series; with_andrews_k() then
    # reports its average in the k column.
    out['hac_andrews'] = (None, partial(hac_ci, k='andrews'))
    for df in ewc_dfs:
        if df < n:
            out[f'ewc_df{df}'] = (df, partial(ewc_ci, df=df))
    out['ewc_rule'] = (ewc_df(n), partial(ewc_ci, df=ewc_df(n)))
    # Data-driven number of cosine terms (ewc_auto_df), chosen series by series like the Andrews k.
    out['ewc_auto'] = (None, partial(ewc_ci, df='auto'))
    # Self-normalisation (Part 3, optional): no Omega estimate, hence no bandwidth at all.
    out['self_norm'] = (None, self_normalised_ci)
    if block_lengths:
        for length in block_lengths:
            out[f'boot_L{length}'] = (rule, partial(bootstrap_ci, block_length=length, k=rule))
        out['boot_rule'] = (rule, partial(bootstrap_ci, block_length=rule_block_length(n), k=rule))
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


def with_andrews_k(table, y):
    """Fill the k column of the data-driven methods with their average choice on the series y: the
    Andrews bandwidth of 'hac_andrews' and the number of cosine terms of 'ewc_auto'."""
    table.loc[table.method == 'hac_andrews', 'k'] = np.mean([andrews_lag(series) for series in y])
    if (table.method == 'ewc_auto').any():
        table.loc[table.method == 'ewc_auto', 'k'] = np.mean([ewc_auto_df(series) for series in y])
    return table


def coverage(params, n, n_rep=2000, seed=0, level=0.95, lags=LAGS, block_lengths=()):
    """score() on n_rep series from the Level 1 simulator, with every method of methods()."""
    y = simulate_y(params, n, n_rep, seed)
    return with_andrews_k(score(y, params.theta, methods(params, n, lags, block_lengths), level), y)


def run_study(designs=None, sample_sizes=SAMPLE_SIZES, n_rep=2000, seed=0, block_lengths=()):
    """coverage() for every design and n. The same seed everywhere gives common random numbers."""
    designs = DESIGNS if designs is None else designs
    tables = [coverage(params, n, n_rep, seed, block_lengths=block_lengths).assign(design=name, n=n)
              for name, params in designs.items() for n in sample_sizes]
    columns = ['design', 'n', 'method', 'k', 'coverage', 'mc_se', 'mean_width', 'buy', 'dont_buy', 'wrong_call']
    return pd.concat(tables, ignore_index=True)[columns]


def plot(results, path, level=0.95):
    """Small multiples, one panel per design: coverage of each method, one line per n."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    order = ['naive', 'hac_k1', 'hac_k2', 'hac_k4', 'hac_k8', 'hac_andrews', 'boot_rule', 'ewc_rule', 'self_norm',
             'oracle']
    labels = ['naive', 'k=1', 'k=2', 'k=4', 'k=8', 'Andrews', 'boot', 'EWC', 'SN', 'oracle']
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
        ax.set_xticks(range(len(order)), labels, rotation=60, fontsize=6.5, color=muted)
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


def plot_bootstrap(results, path, level=0.95):
    """Effect of the mean block length L: coverage (top) and mean width relative to the oracle
    interval (bottom), one column per design, one line per n. The unconnected point on the left
    is the rule-of-thumb HAC interval, which the bootstrap studentises with."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lengths = sorted(int(m[len('boot_L'):]) for m in results.method.unique() if m.startswith('boot_L'))
    boots = [f'boot_L{length}' for length in lengths]
    labels = ['HAC'] + [f'L={length}' for length in lengths]
    colours = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b']
    markers = ['o', 's', '^', 'D']
    ink, muted, grid = '#1a1a19', '#6b6a64', '#e4e3de'

    designs = list(dict.fromkeys(results.design))
    fig, axes = plt.subplots(2, len(designs), figsize=(7.5, 4.0), sharey='row', squeeze=False)
    for col, design in enumerate(designs):
        axes[0, col].axhline(100 * level, color=muted, lw=1, ls='--', zorder=1)
        axes[1, col].axhline(1, color=muted, lw=1, ls='--', zorder=1)
        for n, colour, marker in zip(sorted(results.n.unique()), colours, markers):
            cell = results[(results.design == design) & (results.n == n)].set_index('method')
            rows = [100 * cell.coverage, cell.mean_width / cell.mean_width['oracle']]
            for ax, values in zip(axes[:, col], rows):
                style = {'color': colour, 'marker': marker, 'ms': 4, 'mec': 'white', 'mew': 1, 'zorder': 2}
                ax.plot(range(1, len(boots) + 1), values[boots], lw=2, label=f'n = {n}', **style)
                ax.plot(0, values['hac_rule'], ls='none', **style)
        axes[0, col].set_title(design, fontsize=10, color=ink)
        for ax in axes[:, col]:
            ax.set_xticks(range(len(labels)), labels if ax is axes[1, col] else [''] * len(labels),
                          rotation=45, fontsize=7, color=muted)
            ax.tick_params(axis='y', labelsize=7, colors=muted)
            ax.grid(axis='y', color=grid, lw=0.8)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            for side in ('left', 'bottom'):
                ax.spines[side].set_color(grid)
    axes[0, 0].set_ylabel('coverage (%)', fontsize=8, color=ink)
    axes[1, 0].set_ylabel('width / oracle width', fontsize=8, color=ink)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, fontsize=8, frameon=False, loc='lower center', ncol=len(names),
               title='dashed: nominal 95% (top), oracle width (bottom)', title_fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=2000, help='replications per design and n')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-bootstrap', action='store_true', help='skip the (slower) block bootstrap')
    args = parser.parse_args()
    block_lengths = () if args.no_bootstrap else BLOCK_LENGTHS

    results = run_study(n_rep=args.reps, seed=args.seed, block_lengths=block_lengths)
    out = ROOT / 'data' / 'results' / 'coverage_level1.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    meta = {'reps': args.reps, 'seed': args.seed, 'block_lengths': list(block_lengths),
            'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    figures = ROOT / 'report' / 'figures'
    plot(results, figures / 'coverage_level1.pdf')
    if block_lengths:
        plot_bootstrap(results, figures / 'bootstrap_level1.pdf')

    table = results.pivot_table(index=['design', 'n'], columns='method', values='coverage', sort=False)
    print((100 * table).round(1).to_string())
    print(f'Saved {out.relative_to(ROOT)} and the figures in report/figures/ '
          f'(Monte Carlo se of a 95% coverage: {100 * np.sqrt(0.95 * 0.05 / args.reps):.1f} points)')


if __name__ == '__main__':
    main()
