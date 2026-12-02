"""Level 1 coverage study: how often does each lower bound stay below the true theta? (notes, "Level 1")

Run: pixi run python scripts/coverage.py [--no-bootstrap]      (after `scripts/stock.py build`)
     -> data/results/coverage_level1.csv and report/figures/coverage_level1.pdf
        (+ report/figures/bootstrap_level1.pdf: bootstrap coverage and margin by mean block length)
In code: coverage(YParams(phi=0.6), n=100, n_rep=500)   ->  one row per interval method
         coverage(YParams(), n=100, block_lengths=(2, 5))   ->  adds the block bootstrap (Part 3)
         score(y, theta, methods)   ->  the same table for any series y with known mean (Level 2)

Every study scores the Part 0 rule (amended 30 November 2026): the one-sided 90% lower bound of each
method, Z bought when it is above 0. For every design and number n of measured months, the series are
the first n months of the stored Level 1 series (scripts/stock.py), so all methods and all n see the
same simulated months. Reported: coverage (share of lower bounds at most theta, target 90%), its Monte
Carlo se, the margin (estimate minus lower bound, the one-sided counterpart of the half-width), the buy
rate and the smallest improvement bought with probability 80% (mde, from location-equivariance).
"""
import argparse
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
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
FINAL = Settings()                   # Part 0: one-sided (sided='lower') 90% lower bound, buy if above 0
POWER = 0.80                         # the mde is the improvement bought with this probability
# Processes for the slow methods (block bootstrap: about 0.1 s a series): set SCORE_WORKERS=16 to use 16.
WORKERS = int(os.environ.get('SCORE_WORKERS', '1'))
SLOW = 0.005                         # seconds a series above which a method is spread over WORKERS
_POOL = None


def _call(job):
    method, series, level, sided = job
    return tuple(method(series, level=level, sided=sided))


def evaluate(method, y, level=FINAL.confidence, sided=FINAL.sided):
    """Array (n_rep, 4) of (estimate, se, low, high) of `method` on every series of y. A method slower than
    SLOW seconds on the first series runs on WORKERS processes (results do not depend on WORKERS)."""
    global _POOL
    start = time.perf_counter()
    out = [_call((method, y[0], level, sided))]
    rest = [(method, series, level, sided) for series in y[1:]]
    slow = time.perf_counter() - start > SLOW and len(rest) > 50
    if slow and WORKERS > 1:
        try:
            pickle.dumps(method)
        except (pickle.PicklingError, AttributeError, TypeError):
            slow = False
    if slow and WORKERS > 1:
        if _POOL is None:
            # One BLAS thread per worker process (read when the workers start).
            os.environ.update({k: '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                'VECLIB_MAXIMUM_THREADS')})
            _POOL = ProcessPoolExecutor(WORKERS)
        out += list(_POOL.map(_call, rest, chunksize=max(1, len(rest) // (4 * WORKERS))))
    else:
        out += [_call(job) for job in rest]
    return np.array(out, dtype=float)

# Dependence designs, from the easy i.i.d. case to the full Level 1 simulator (notes, Section "Level 1").
# Each one switches on one more ingredient, so a drop in coverage can be traced to its cause.
DESIGNS = {
    'iid': YParams(phi=0.0, vol_ratio=1.0, tail_df=None),   # Section 2.2.1: the naive interval is exact
    'ar': YParams(vol_ratio=1.0, tail_df=None),             # + AR(1) with phi = 0.3
    'ar_tails': YParams(vol_ratio=1.0),                     # + Student-t(5) shocks
    'full': YParams(),                                      # + persistent volatility regimes (default)
    'strong_ar': YParams(phi=0.6),                          # full design with stronger dependence
}
SAMPLE_SIZES = (60, 120, 180, 240)   # measured months; 180 = our real preview (240 months minus 60 of window)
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
            if length != 'rule':    # ('rule',) adds only the bootstrap with the rule-of-thumb block length
                out[f'boot_L{length}'] = (rule, partial(bootstrap_ci, block_length=length, k=rule))
        out['boot_rule'] = (rule, partial(bootstrap_ci, block_length=rule_block_length(n), k=rule))
    # Benchmark with the true long-run variance: the best HAC could do if it estimated Omega exactly.
    out['oracle'] = (None, partial(known_variance_ci, omega=params.long_run_variance))
    return out


def score(y, theta, methods, level=FINAL.confidence, sided=FINAL.sided, power=POWER):
    """Score every interval method on the series y (n_rep series, e.g. an array n_rep x n) whose true
    mean is theta, at the Part 0 rule by default (one-sided 90% lower bound).

    Works for any source of series: the Level 1 simulator, the pipeline run on fresh synthetic panels
    in Level 2, the Part 4 timelines. `methods` is {name: (k, function (series, level, sided) ->
    Interval)} as returned by methods(). Columns:
      coverage    share of series whose lower bound is at most theta (sided='two': whose interval
                  contains theta), and mc_se its Monte Carlo se
      margin      mean of estimate - lower bound (the half-width of a two-sided interval)
      buy         share of lower bounds above 0 ("Z has value")
      false_buy   share of buys when theta <= 0 (0 when theta > 0)
      mde         smallest improvement bought with probability `power`: the methods are location-
                  equivariant, so on the same noise with mean d instead of theta every bound moves by
                  d - theta and Z is bought iff d > theta - low; mde is the `power` quantile of theta - low
    """
    rows = []
    for name, (k, method) in methods.items():
        values = evaluate(method, y, level, sided)
        estimate, low, high = values[:, 0], values[:, 2], values[:, 3]
        covered = low <= theta if sided == 'lower' else (low <= theta) & (theta <= high)
        rate = covered.mean()
        buy = low > 0
        rows.append({'method': name, 'k': k, 'coverage': rate,
                     'mc_se': np.sqrt(rate * (1 - rate) / len(low)),
                     'margin': (estimate - low).mean(), 'buy': buy.mean(),
                     'false_buy': buy.mean() if theta <= 0 else 0.0,
                     'mde': float(np.quantile(theta - low, power))})
    return pd.DataFrame(rows)


def with_andrews_k(table, y):
    """Fill the k column of the data-driven methods with their average choice on the series y: the
    Andrews bandwidth of 'hac_andrews' and the number of cosine terms of 'ewc_auto'."""
    table.loc[table.method == 'hac_andrews', 'k'] = np.mean([andrews_lag(series) for series in y])
    if (table.method == 'ewc_auto').any():
        table.loc[table.method == 'ewc_auto', 'k'] = np.mean([ewc_auto_df(series) for series in y])
    return table


COLUMNS = ['design', 'n', 'method', 'k', 'coverage', 'mc_se', 'margin', 'buy', 'false_buy', 'mde']


def coverage(params, n, n_rep=2000, seed=0, level=FINAL.confidence, lags=LAGS, block_lengths=(), y=None):
    """score() on n_rep series from the Level 1 simulator (or on the given series y), with every method
    of methods()."""
    y = simulate_y(params, n, n_rep, seed) if y is None else y
    return with_andrews_k(score(y, params.theta, methods(params, n, lags, block_lengths), level), y)


def run_study(designs=None, sample_sizes=SAMPLE_SIZES, block_lengths=(), n_rep=None):
    """coverage() for every design and n on the stored Level 1 series ('L1 <design>' in the stock): the
    first n months of the same series for every n. n_rep limits the number of series used."""
    from stock import load
    designs = DESIGNS if designs is None else designs
    tables = []
    for name, params in designs.items():
        stored = load(f'L1 {name}')
        for n in sample_sizes:
            y = stored.first(n)[:n_rep]
            tables.append(coverage(params, n, block_lengths=block_lengths, y=y).assign(design=name, n=n))
    return pd.concat(tables, ignore_index=True)[COLUMNS]


def plot(results, path, level=FINAL.confidence):
    """Small multiples, one panel per design: coverage of each lower bound, one line per n."""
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
                              title=f'one-sided {100 * level:g}% lower bounds\ndashed: nominal {100 * level:g}%',
                              title_fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_bootstrap(results, path, level=FINAL.confidence):
    """Effect of the mean block length L: coverage (top) and margin relative to the oracle bound
    (bottom), one column per design, one line per n. The unconnected point on the left is the
    rule-of-thumb HAC bound, which the bootstrap studentises with."""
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
            rows = [100 * cell.coverage, cell.margin / cell.margin['oracle']]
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
    axes[1, 0].set_ylabel('margin / oracle margin', fontsize=8, color=ink)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, fontsize=8, frameon=False, loc='lower center', ncol=len(names),
               title=f'one-sided {100 * level:g}% lower bounds; dashed: nominal {100 * level:g}% (top), '
                     'oracle margin (bottom)', title_fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=None, help='use only the first REPS stored series')
    parser.add_argument('--no-bootstrap', action='store_true', help='skip the (slower) block bootstrap')
    parser.add_argument('--block-lengths', action='store_true',
                        help='also every mean block length of BLOCK_LENGTHS (slow: about 0.1 s a series each)')
    args = parser.parse_args()
    block_lengths = () if args.no_bootstrap else BLOCK_LENGTHS if args.block_lengths else ('rule',)

    results = run_study(block_lengths=block_lengths, n_rep=args.reps)
    out = ROOT / 'data' / 'results' / 'coverage_level1.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    meta = {'reps': args.reps or 'all stored', 'stock': 'L1 <design>', 'level': FINAL.confidence,
            'sided': FINAL.sided, 'block_lengths': list(block_lengths),
            'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    figures = ROOT / 'report' / 'figures'
    plot(results, figures / 'coverage_level1.pdf')
    if args.block_lengths and not args.no_bootstrap:
        plot_bootstrap(results, figures / 'bootstrap_level1.pdf')

    table = results.pivot_table(index=['design', 'n'], columns='method', values='coverage', sort=False)
    print((100 * table).round(1).to_string())
    reps = args.reps or 2000
    print(f'Saved {out.relative_to(ROOT)} and the figures in report/figures/ '
          f'(Monte Carlo se of a 90% coverage with {reps} series: {100 * np.sqrt(0.9 * 0.1 / reps):.2f} points)')


if __name__ == '__main__':
    main()
