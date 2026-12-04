"""Figure and table of the exploratory pipeline variants (scripts/ta_variants.py), next to the final run.

Run: pixi run python scripts/real_variants_figures.py
     -> report/figures/final/real_variants.pdf and report/tables/real_variants.tex

Everything is read from report/results/ta_variants/variants.csv and report/results/final/ (committed
outputs, no licensed data); nothing is re-estimated. Means and bounds are in basis points of return per
month (the exponential utility is divided by eta, as in variants.csv). The style is that of
report_figures.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from real_figures import (
    BP,
    FINAL,
    INK,
    INK_2,
    MUTED,
    STYLE,
    WIDTH,
    _axes,
    _bp,
    _pyplot,
    _save,
    _write,
)

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ROOT / 'report' / 'results' / 'ta_variants'
LABELS = {'final': 'Final run (pre-registered)', 'half_scale': 'Features ranked in [-0.5, 0.5]',
          'raw_target': 'Raw return as target', 'top_bottom_20': 'Top/bottom 20% book',
          'exp_utility': 'Exponential utility, eta = 5', 'wide_alphas': 'Ridge penalties up to 1e4',
          'combined': 'All five changes'}


def sharpe(q):
    return float(np.sqrt(12) * q.mean() / q.std(ddof=1))


def rows(final=FINAL, variants=VARIANTS):
    """The final run and the six variants: one row each, with the same columns as variants.csv."""
    y = pd.read_csv(final / 'y_series.csv')
    bounds = pd.read_csv(final / 'intervals.csv').set_index('method').low
    outside = pd.read_csv(final / 'outside.csv').set_index('role').low
    official = {'variant': 'final', 'mean_y': y.y.mean(), 'ewc_low': bounds['EWC'],
                'self_norm_low': bounds['self-normalised'], 'ewc_low_bonferroni': np.nan, 'p_value': np.nan,
                'holm_value': np.nan, 'part4_low': outside['secondary'], 'share_y_positive': (y.y > 0).mean(),
                'q0': y.q0.mean(), 'q1': y.q1.mean(), 'sharpe0': sharpe(y.q0), 'sharpe1': sharpe(y.q1),
                'turnover0': y.turnover0.mean(), 'turnover1': y.turnover1.mean()}
    return pd.concat([pd.DataFrame([official]), pd.read_csv(variants / 'variants.csv')], ignore_index=True)


def figure(table):
    """Left: estimate and one-sided 90% EWC bound of Y_t. Right: annualised Sharpe ratio of both books."""
    plt = _pyplot()
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={'width_ratios': [1.35, 1]},
                                      sharey=True)
    positions = np.arange(len(table))[::-1].astype(float)
    positions[1:] -= 0.5                                            # a gap after the official run
    colour, marker = STYLE['ewc'][1], STYLE['ewc'][2]
    _axes(left, grid='x')
    top = max(4.0, BP * table.mean_y.max() + 4)
    for pos, r in zip(positions, table.itertuples()):
        left.annotate('', xy=(top, pos), xytext=(BP * r.ewc_low, pos),
                      arrowprops={'arrowstyle': '-|>', 'color': colour, 'lw': 1.2, 'shrinkA': 0, 'shrinkB': 0,
                                  'mutation_scale': 7})
        left.plot(BP * r.ewc_low, pos, '|', color=colour, ms=9, mew=1.6)
        if np.isfinite(r.ewc_low_bonferroni):
            left.plot(BP * r.ewc_low_bonferroni, pos, '|', color=MUTED, ms=7, mew=1.2)
        left.plot(BP * r.mean_y, pos, marker, color=INK if r.variant == 'final' else colour, ms=5, mec='white',
                  mew=0.5, zorder=3)
        left.annotate(f'{BP * r.ewc_low:.1f}', (BP * r.ewc_low, pos), xytext=(-3, 5), textcoords='offset points',
                      ha='right', fontsize=6.5, color=INK_2)
    left.axvline(0, color=INK, lw=0.8)
    left.set_xlim(None, top + 0.5)
    left.set_xlabel('value of Z, bp per month\n(dot: mean; bar and arrow: one-sided 90% EWC bound;\n'
                    'grey bar: Bonferroni 98.3%)')
    left.set_yticks(positions, [LABELS[v] for v in table.variant], fontsize=6.5)
    left.tick_params(axis='y', length=0)
    left.set_ylim(positions[-1] - 0.6, positions[0] + 0.7)

    _axes(right, grid='x')
    for pos, r in zip(positions, table.itertuples()):
        right.plot([r.sharpe0, r.sharpe1], [pos, pos], color=MUTED, lw=1, zorder=1)
        right.plot(r.sharpe0, pos, 'o', color=INK_2, ms=4.5, mec='white', mew=0.5, zorder=2,
                   label='B only' if pos == positions[0] else None)
        right.plot(r.sharpe1, pos, marker, color=colour, ms=5, mec='white', mew=0.5, zorder=3,
                   label='B and Z' if pos == positions[0] else None)
    right.axvline(0, color=INK, lw=0.8)
    right.set_xlabel('annualised Sharpe ratio of the book')
    right.tick_params(axis='y', length=0)
    right.legend(loc='lower right', fontsize=6.5, frameon=False)
    fig.suptitle('Pipeline variants suggested by the tutors (exploratory)', x=0.02, ha='left', fontsize=8.5)
    fig.tight_layout()
    _save(fig, 'real_variants')


def table_tex(table):
    """The final run and the six variants, in bp per month (books in % per month)."""
    lines = ['\\begin{tabular}{@{}lrrrrrlrrrr@{}}', '\\toprule',
             ('variant & mean & EWC 90\\% & SN 90\\% & EWC 98.3\\% & $p$ & Holm & $Q^{(0)}$ & $Q^{(1)}$ & '
             'SR$^{(0)}$ & SR$^{(1)}$ \\\\'), '\\midrule']
    for r in table.itertuples():
        name = 'final run' if r.variant == 'final' else r.variant.replace('_', '\\_')
        extra = ('--- & --- & ---' if r.variant == 'final' else
                 f'{_bp(r.ewc_low_bonferroni)} & {r.p_value:.2f} & {"value" if r.holm_value else "no"}')
        books = ' & '.join(f'{v:+.2f}'.replace('-', '$-$') for v in (100 * r.q0, 100 * r.q1, r.sharpe0, r.sharpe1))
        lines.append(f'{name} & {_bp(r.mean_y)} & {_bp(r.ewc_low)} & {_bp(r.self_norm_low)} & {extra} & {books} \\\\')
        if r.variant == 'final':
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}']
    _write('variants', lines)


def main():
    table = rows()
    figure(table)
    table_tex(table)


if __name__ == '__main__':
    main()
