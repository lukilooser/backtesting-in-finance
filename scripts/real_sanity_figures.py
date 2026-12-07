"""Figure and tables of the sanity checks of the data and of the model (scripts/sanity_checks.py).

Run: pixi run python scripts/real_sanity_figures.py
     -> report/figures/final/real_sanity.pdf, report/tables/real_sanity_ladder.tex and
        report/tables/real_sanity_signals.tex

Everything is read from report/results/sanity/ (committed outputs, no licensed data); nothing is
re-estimated. The style is that of report_figures.py; the colours are its first categorical slots in
their fixed order.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from real_figures import (
    BAND,
    INK,
    INK_2,
    STYLE,
    WIDTH,
    _axes,
    _pyplot,
    _save,
    _write,
)

ROOT = Path(__file__).resolve().parents[1]
SANITY = ROOT / 'report' / 'results' / 'sanity'
# The books of the ladder drawn in the figure, in order, with their label and colour.
LADDER = {'one_feature': ('1 feature (Mom12m)', STYLE['ewc'][1]),
          'classic': ('8 classic signals', STYLE['sn'][1]),
          'price_b': ('42 Price features (B)', STYLE['hac'][1]),
          'price_b_z': ('B and Z (final run)', STYLE['andrews'][1]),
          'all_predictors': ('B, Z and every other predictor', STYLE['boot'][1]),
          'ols_price_b_z': ('B and Z, least squares', STYLE['ppi_sn'][1])}
PERIODS = ['1968-1999', '2000-2004', '2005-2019']


def load(sanity=SANITY):
    books = pd.read_csv(sanity / 'ladder_books.csv', index_col=0)
    return {'books': books, 'ladder': pd.read_csv(sanity / 'ladder.csv'),
            'signals': pd.read_csv(sanity / 'single_features.csv')}


def decimal_months(yyyymm):
    yyyymm = np.asarray(yyyymm)
    return yyyymm // 100 + (yyyymm % 100 - 0.5) / 12


def figure(data):
    """Cumulative log net return of each book of the ladder, 1968-2019 (trading months)."""
    plt = _pyplot()
    books = data['books']
    x = decimal_months(books.index.to_numpy())
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    _axes(ax, grid='y')
    ax.axvspan(2005, 2020, color=BAND, lw=0, zorder=0)
    ax.annotate('evaluation of the\nfinal run, 2005-2019', (2012.5, 1), xycoords=('data', 'axes fraction'),
                ha='center', va='top', fontsize=6.5, color=INK_2)
    for book, (label, colour) in LADDER.items():
        cumulative = np.log1p(books[book]).cumsum()
        ax.plot(x, cumulative, color=colour, lw=1.2, label=label)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlim(x[0], 2020)
    ax.set_ylabel('cumulative log net return')
    ax.legend(loc='upper left', fontsize=6.5, ncol=2, handlelength=1.6)
    ax.set_title('The same pipeline over the whole history: it earns before 2000, not after 2005', loc='left')
    fig.tight_layout()
    _save(fig, 'real_sanity')


def _signed(value, digits=2):
    return f'{value:+.{digits}f}'.replace('-', '$-$')


def table_ladder(data):
    """Mean net return (% per month) and annualised Sharpe ratio of every book, by period."""
    ladder = data['ladder']
    lines = ['\\begin{tabular}{@{}lr' + 'rr' * len(PERIODS) + '@{}}', '\\toprule',
             'book & features & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{p}}}' for p in PERIODS) + ' \\\\',
             ' & & ' + ' & '.join('mean & SR' for _ in PERIODS) + ' \\\\', '\\midrule']
    labels = {k: v[0] for k, v in LADDER.items()} | {'ols_price_b': 'B, least squares', 'noise': 'noise feature',
                                                      'noise_oracle': 'noise and next-month return (leak)'}
    for book in [*LADDER, 'ols_price_b', 'noise', 'noise_oracle']:
        rows = ladder[ladder.book == book].set_index('period')
        cells = ' & '.join(f'{_signed(100 * rows.loc[p, "mean"])} & {_signed(rows.loc[p, "sharpe"], 1)}'
                           for p in PERIODS)
        lines.append(f'{labels[book]} & {int(rows.n_features.iloc[0])} & {cells} \\\\')
        if book == 'ols_price_b':
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}']
    _write('sanity_ladder', lines)


def table_signals(data):
    """Single classic signals without any model: mean return (% per month) and t-statistic, by period."""
    signals = data['signals']
    lines = ['\\begin{tabular}{@{}l' + 'rr' * len(PERIODS) + '@{}}', '\\toprule',
             'signal & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{p}}}' for p in PERIODS) + ' \\\\',
             ' & ' + ' & '.join('mean & $t$' for _ in PERIODS) + ' \\\\', '\\midrule']
    for feature, rows in signals.groupby('feature', sort=False):
        rows = rows.set_index('period')
        cells = ' & '.join(f'{_signed(100 * rows.loc[p, "mean"])} & {_signed(rows.loc[p, "t"], 1)}' for p in PERIODS)
        lines.append(f'{feature} & {cells} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    _write('sanity_signals', lines)


def main():
    data = load()
    figure(data)
    table_ladder(data)
    table_signals(data)


if __name__ == '__main__':
    main()
