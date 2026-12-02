"""Synthesis of the interval methods (Parts 2-3): where each one breaks, the trade-off, the decisions.

Run: pixi run python scripts/compare_methods.py      (after coverage.py and coverage_level2.py)
     -> report/figures/methods_ladder.pdf, methods_tradeoff.pdf, methods_decisions.pdf
        and data/results/methods_scorecard.csv
In code: ladder_table(level1, level2, ratios)   ->  one row per scenario and method, n = 180

Reads the Level 1 and Level 2 coverage studies (Part 0 rule: one-sided 90% lower bounds) and puts every
method on one scale of dependence: the true long-run variance ratio Omega / gamma_0 of each scenario,
(1 + phi) / (1 - phi) at Level 1 and n Var(Y_bar) / Var(Y_t) across the saved pipeline series at Level 2.
Margins (estimate minus lower bound) are relative to the oracle bound of the same scenario, so 1 is the
margin a calibrated bound needs.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from coverage import DESIGNS as LEVEL1_DESIGNS
from coverage import FINAL

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
FIGURES = ROOT / 'report' / 'figures'
N = 180   # our preview

# Methods compared, by family, in the fixed order of the categorical palette (one hue and one marker each).
METHODS = [
    ('naive', 'Naive', 'normal quantile', '#2a78d6', 'o'),
    ('hac_rule', 'HAC (rule k)', 'normal quantile', '#eb6834', 's'),
    ('hac_andrews', 'HAC (Andrews k)', 'normal quantile', '#1baf7a', 'D'),
    ('boot_rule', 'Block bootstrap', 'resampling', '#eda100', '^'),
    ('self_norm', 'Self-normalised', 'fixed smoothing', '#e87ba4', 'v'),
    ('ewc_df8', 'EWC, 8 terms', 'fixed smoothing', '#008300', 'P'),
    ('ewc_df4', 'EWC, 4 terms', 'fixed smoothing', '#6250d6', 'X'),
]
ORACLE = ('oracle', 'Oracle (true variance)', '#1a1a19')

# Scenarios at n = 180, as (level, design, short label).
SCENARIOS = [
    (1, 'iid', 'L1 i.i.d.'),
    (2, 'iid_market', 'L2 i.i.d. market'),
    (2, 'iid', 'L2 default'),
    (1, 'full', 'L1 AR 0.3'),
    (1, 'strong_ar', 'L1 AR 0.6'),
    (2, 'signal_1', 'L2 persistent Z (s=1)'),
    (2, 'signal_2', 'L2 persistent Z (s=2)'),
]
LONG_MEMORY = ('signal_1', 'signal_2')
INK, MUTED, GRID = '#1a1a19', '#6b6a64', '#e4e3de'


def dependence_ratio(ys):
    """True Omega / gamma_0 estimated across replications: n Var(Y_bar) over the mean within-series variance."""
    ys = np.asarray(ys, dtype=float)
    if ys.ndim != 2 or ys.shape[0] < 2:
        raise ValueError('need an array (replications, n) with at least 2 replications')
    return float(ys.shape[1] * ys.mean(axis=1).var(ddof=1) / ys.var(axis=1, ddof=1).mean())


def ladder_table(level1, level2, level2_ratios, n=N):
    """One row per scenario and method at sample size n, ordered by increasing dependence, with the width
    relative to the oracle of the same scenario. `level2_ratios` is {design: Omega / gamma_0}."""
    keys = [m[0] for m in METHODS] + [ORACLE[0]]
    rows = []
    for level, design, label in SCENARIOS:
        if level == 1:
            cell = level1[(level1.design == design) & (level1.n == n)]
            phi = LEVEL1_DESIGNS[design].phi
            ratio = (1 + phi) / (1 - phi)
        else:
            cell = level2[level2.design == design]
            ratio = level2_ratios[design]
        cell = cell.set_index('method')
        missing = [k for k in keys if k not in cell.index]
        if missing:
            raise ValueError(f'{label}: methods missing from the results: {missing}')
        oracle_margin = cell.margin['oracle']
        for key in keys:
            row = cell.loc[key]
            rows.append({'scenario': label, 'level': level, 'design': design, 'ratio': ratio, 'method': key,
                         'coverage': row.coverage, 'margin_rel': row.margin / oracle_margin,
                         'buy': row.get('buy', np.nan), 'false_buy': row.get('false_buy', np.nan)})
    table = pd.DataFrame(rows)
    order = table.drop_duplicates('scenario').sort_values('ratio', kind='stable').scenario.tolist()
    table['position'] = table.scenario.map({s: i for i, s in enumerate(order)})
    return table.sort_values(['position', 'method'], kind='stable').reset_index(drop=True)


def scorecard(level1, level2):
    """Per method: coverage and relative margin over all Level 1 cells (4 sizes x 5 designs), and at
    Level 2 under short (iid, iid_market) and long memory (signal_1, signal_2)."""
    def rel(table, keys):
        oracle = table[table.method == 'oracle'].set_index(keys).margin
        out = table.set_index(keys)
        return out.assign(margin_rel=out.margin / oracle.reindex(out.index).to_numpy()).reset_index()

    l1 = rel(level1, ['design', 'n'])
    l2 = rel(level2, ['design'])
    rows = []
    for key, label, family, _, _ in METHODS + [(ORACLE[0], ORACLE[1], 'benchmark', None, None)]:
        a = l1[l1.method == key]
        short = l2[(l2.method == key) & ~l2.design.isin(LONG_MEMORY)]
        long = l2[(l2.method == key) & l2.design.isin(LONG_MEMORY)]
        rows.append({'method': label, 'family': family,
                     'L1 coverage min': 100 * a.coverage.min(), 'L1 coverage max': 100 * a.coverage.max(),
                     'L1 margin min': a.margin_rel.min(), 'L1 margin max': a.margin_rel.max(),
                     'L2 short coverage': 100 * short.coverage.mean(), 'L2 short margin': short.margin_rel.mean(),
                     'L2 long coverage min': 100 * long.coverage.min(), 'L2 long coverage max': 100 * long.coverage.max(),
                     'L2 long margin': long.margin_rel.mean()})
    return pd.DataFrame(rows)


def _style(ax):
    ax.tick_params(labelsize=7, colors=MUTED)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)


def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def plot_ladder(table, path, band=0.015, level=FINAL.confidence):
    """Coverage (top) and margin relative to the oracle (bottom) of each method, scenarios ordered by the
    true dependence Omega / gamma_0. The grey band is the level +/- 1.5 points (about 2 Monte Carlo se)."""
    plt = _pyplot()
    scenarios = table.drop_duplicates('position').sort_values('position')
    x = scenarios.position.to_numpy()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 5.6), sharex=True, gridspec_kw={'height_ratios': [1.25, 1]})
    top.axhspan(100 * (level - band), 100 * (level + band), color=GRID, zorder=0)
    top.axhline(100 * level, color=MUTED, lw=1, ls='--', zorder=1)
    bottom.axhline(1, color=MUTED, lw=1, ls='--', zorder=1)
    for key, label, _, colour, marker in METHODS:
        rows = table[table.method == key].sort_values('position')
        style = {'color': colour, 'marker': marker, 'ms': 5, 'mec': 'white', 'mew': 0.8, 'lw': 1.6, 'zorder': 3}
        top.plot(rows.position, 100 * rows.coverage, label=label, **style)
        bottom.plot(rows.position, rows.margin_rel, **style)
    oracle = table[table.method == 'oracle'].sort_values('position')
    top.plot(oracle.position, 100 * oracle.coverage, color=INK, ls=':', marker='o', mfc='none', ms=5, lw=1,
             label=ORACLE[1], zorder=2)
    level2 = scenarios[scenarios.level == 2].position
    for ax in (top, bottom):
        for p in level2:
            ax.axvspan(p - 0.45, p + 0.45, color='#f4f2ee', zorder=0)
        _style(ax)
    top.set_ylabel(f'coverage of the one-sided {100 * level:g}% bound (%)', fontsize=8, color=INK)
    bottom.set_ylabel('margin / oracle margin', fontsize=8, color=INK)
    labels = [s.replace(' ', '\n', 1).replace(' (', '\n(') + f'\n{r:.1f}' for s, r in zip(scenarios.scenario, scenarios.ratio)]
    bottom.set_xticks(x, labels, fontsize=6.5, color=INK, rotation=0)
    bottom.set_xlabel('scenarios ordered by the true dependence $\\Omega/\\gamma_0$ (last line); '
                      'shaded: Level 2, the pipeline itself', fontsize=7.5, color=MUTED)
    handles, names = top.get_legend_handles_labels()
    fig.legend(handles, names, fontsize=7, frameon=False, ncol=4, loc='upper center')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, path)


def plot_tradeoff(table, path, designs=('full', 'strong_ar', 'signal_1'), band=0.015, level=FINAL.confidence):
    """Coverage against margin relative to the oracle, one panel per scenario: the target is the oracle
    point (margin 1, coverage 90%); low-left is over-confident, right is more cautious than needed."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(designs), figsize=(7.2, 2.9), sharex=True)
    for ax, design in zip(np.atleast_1d(axes), designs):
        cell = table[table.design == design]
        ax.axhspan(100 * (level - band), 100 * (level + band), color=GRID, zorder=0)
        ax.axhline(100 * level, color=MUTED, lw=1, ls='--', zorder=1)
        ax.axvline(1, color=MUTED, lw=1, ls='--', zorder=1)
        for key, label, _, colour, marker in METHODS:
            row = cell[cell.method == key].iloc[0]
            ax.plot(row.margin_rel, 100 * row.coverage, marker=marker, color=colour, ms=7, mec='white', mew=0.8,
                    ls='none', label=label, zorder=3)
        oracle = cell[cell.method == 'oracle'].iloc[0]
        ax.plot(oracle.margin_rel, 100 * oracle.coverage, marker='o', mfc='none', mec=INK, ms=9, mew=1.4, ls='none',
                label=ORACLE[1], zorder=4)
        low = min(100 * cell.coverage.min(), 80) - 3
        ax.set_ylim(low, 99)
        ax.set_xlim(0.2, 1.6)
        ax.set_title(f'{cell.scenario.iloc[0]}  ($\\Omega/\\gamma_0$ = {cell.ratio.iloc[0]:.1f})', fontsize=7.5, color=INK)
        ax.set_xlabel('margin / oracle margin', fontsize=7.5, color=INK)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel('coverage (%)', fontsize=8, color=INK)
    handles, names = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, names, fontsize=7, frameon=False, ncol=4, loc='lower center')
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    _save(fig, path)


def interval_functions(n, omega):
    """The compared methods as {key: y -> Interval}, with the tuning of the coverage studies at length n;
    `omega` is the true long-run variance for the oracle."""
    from functools import partial

    from inference import (
        bootstrap_ci,
        ewc_ci,
        hac_ci,
        known_variance_ci,
        naive_ci,
        newey_west_lag,
        rule_block_length,
        self_normalised_ci,
    )
    k = newey_west_lag(n)
    return {'naive': naive_ci, 'hac_rule': partial(hac_ci, k=k), 'hac_andrews': partial(hac_ci, k='andrews'),
            'boot_rule': partial(bootstrap_ci, block_length=rule_block_length(n), k=k),
            'self_norm': self_normalised_ci, 'ewc_df8': partial(ewc_ci, df=8), 'ewc_df4': partial(ewc_ci, df=4),
            'oracle': partial(known_variance_ci, omega=omega)}


def false_claims(ys, theta):
    """{method: share of series whose one-sided lower bound (Part 0 level) is above 0} after shifting the
    series so that the true mean is 0 ("Z is worthless"). The methods are location-equivariant, so the
    dependence is unchanged and only the decision changes; a calibrated one-sided 90% bound wrongly claims
    value 10% of the time."""
    ys = np.asarray(ys, dtype=float) - theta
    omega = ys.shape[1] * ys.mean(axis=1).var(ddof=1)
    return {key: float(np.mean([method(y, level=FINAL.confidence, sided=FINAL.sided).low > 0 for y in ys]))
            for key, method in interval_functions(ys.shape[1], omega).items()}


def plot_decisions(table, null_claims, path, design='signal_1'):
    """Left: share of previews wrongly claiming that Z has value when it is worthless (series shifted to
    theta* = 0). Right: share claiming value when it truly has (the actual design, theta* > 0); the oracle
    share is what the data can honestly support. Both under the long memory of `design`."""
    plt = _pyplot()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    cell = table[table.design == design].set_index('method')
    y = np.arange(len(METHODS))[::-1]
    names = [m[1] for m in METHODS]
    panels = [(left, [100 * null_claims[m[0]] for m in METHODS], 100 * null_claims['oracle'],
               'Z worthless: false claims of value (%)'),
              (right, [100 * cell.buy[m[0]] for m in METHODS], 100 * cell.buy['oracle'],
               'Z valuable: claims of value (%)')]
    for ax, values, oracle, xlabel in panels:
        ax.barh(y, values, color=[m[3] for m in METHODS], height=0.62, edgecolor='white', lw=1.5, zorder=3)
        top = max(values + [oracle])
        for yi, v in zip(y, values):
            # Keep the value label clear of the oracle line when the bar ends just before it.
            x = oracle + top * 0.02 if oracle - top * 0.08 < v < oracle else v + top * 0.015
            ax.text(x, yi, f'{v:.0f}%', va='center', fontsize=7, color=INK)
        ax.axvline(oracle, color=INK, ls='--', lw=1.2, zorder=4)
        ax.text(oracle, -0.95, f'oracle {oracle:.0f}%', fontsize=7, color=INK, ha='center', va='top')
        ax.set_xlim(0, top * 1.15)
        ax.set_ylim(-1.3, len(METHODS) - 0.4)
        ax.set_xlabel(xlabel, fontsize=7.5, color=INK)
        _style(ax)
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.grid(axis='y', visible=False)
    left.set_yticks(y, names, fontsize=7, color=INK)
    fig.suptitle(f'Decisions under long memory ({cell.scenario.iloc[0]}, $\\Omega/\\gamma_0$ = {cell.ratio.iloc[0]:.1f})',
                 fontsize=8, color=INK)
    fig.tight_layout()
    _save(fig, path)


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.clf()


def main():
    level1 = pd.read_csv(RESULTS / 'coverage_level1.csv')
    level2 = pd.read_csv(RESULTS / 'coverage_level2.csv')
    oracle_theta = pd.read_csv(RESULTS / 'level2_oracle.csv').set_index('design').theta
    with np.load(RESULTS / 'level2_ys.npz') as saved:
        ratios = {name: dependence_ratio(saved[name]) for name in saved.files}
        null = {design: false_claims(saved[design], oracle_theta[design]) for design in LONG_MEMORY}
    table = ladder_table(level1, level2, ratios)
    plot_ladder(table, FIGURES / 'methods_ladder.pdf')
    plot_tradeoff(table, FIGURES / 'methods_tradeoff.pdf')
    plot_decisions(table, null['signal_1'], FIGURES / 'methods_decisions.pdf')
    claims = table[table.design.isin(LONG_MEMORY)].pivot_table(index='method', columns='design', values='buy')
    claims = claims.join(pd.DataFrame(null).add_suffix(' if worthless'))
    print((100 * claims).round(1).to_string())
    card = scorecard(level1, level2)
    card.to_csv(RESULTS / 'methods_scorecard.csv', index=False)
    pd.set_option('display.width', 200)
    print(card.round(2).to_string(index=False))
    print('\nSaved report/figures/methods_{ladder,tradeoff,decisions}.pdf and data/results/methods_scorecard.csv')


if __name__ == '__main__':
    main()
