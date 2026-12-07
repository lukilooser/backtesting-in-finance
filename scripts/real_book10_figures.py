"""Figures and table of the equal-weighted top/bottom 10% book (scripts/top_bottom_10.py).

Run: pixi run python scripts/real_book10_figures.py
     -> report/figures/final/real_book10.pdf, real_book10_books.pdf, real_book10_series.pdf,
        real_book10_bounds.pdf and report/tables/real_book10.tex

Everything is read from report/results/top_bottom_10/ (committed outputs, no licensed data); nothing is
re-estimated. The style is that of report_figures.py. real_book10_series and real_book10_bounds are the
final run's figures real_series and real_bounds (real_figures.py) drawn on the 10% variant's outputs.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from real_figures import BAND, INK, INK_2, STYLE, WIDTH, _axes, _pyplot, _save, _write

ROOT = Path(__file__).resolve().parents[1]
TEN = ROOT / 'report' / 'results' / 'top_bottom_10'
BP = 1e4
BOOKS = {'rank': ('rank weights (final run)', STYLE['ewc'][1], 'o'),
         'top_bottom_10': ('equal weights, top/bottom 10%', STYLE['sn'][1], 's')}
PERIODS = ['1968-1999', '1990-2004', '2005-2019', '1990-2019']


def load(ten=TEN):
    history = pd.read_csv(ten / 'long_history.csv', header=[0, 1], index_col=0)
    return {'periods': pd.read_csv(ten / 'by_period.csv'), 'history': history,
            'variant': pd.read_csv(ten / 'variants.csv')}


def decimal_months(yyyymm):
    yyyymm = np.asarray(yyyymm)
    return yyyymm // 100 + (yyyymm % 100 - 0.5) / 12


def figure(data):
    """Left: mean of Y_t and its one-sided 90% EWC bound by period and book. Right: cumulative Y_t."""
    plt = _pyplot()
    periods, history = data['periods'], data['history']
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.2), gridspec_kw={'width_ratios': [1, 1.25]})
    _axes(left, grid='x')
    rows = [(p, b) for p in PERIODS for b in BOOKS]
    for i, (period, book) in enumerate(rows):
        r = periods[(periods.period == period) & (periods.book == book)]
        if r.empty:
            continue
        r = r.iloc[0]
        _, colour, marker = BOOKS[book]
        y = len(rows) - 1 - i - (i // 2) * 0.6
        left.plot([BP * r.ewc_low, BP * r.mean_y], [y, y], color=colour, lw=1.6)
        left.plot([BP * r.ewc_low] * 2, [y - 0.18, y + 0.18], color=colour, lw=1.6)
        left.plot(BP * r.mean_y, y, marker=marker, color=colour, ms=5.5, mec='white', mew=0.6, ls='none')
        if book == 'rank':
            left.annotate(period, (0, y + 0.55), xycoords=('axes fraction', 'data'), fontsize=6.5, color=INK_2)
    left.axvline(0, color=INK, lw=0.8)
    left.set_yticks([])
    left.set_xlabel('value of $Z$, bp per month')
    left.set_title('Mean and one-sided 90% lower bound', loc='left')
    _axes(right, grid='y')
    right.axvspan(2005, 2020, color=BAND, lw=0, zorder=0)
    for book, (label, colour, _) in BOOKS.items():
        y = history[book]['y']
        right.plot(decimal_months(y.index.to_numpy()), BP * y.cumsum(), color=colour, lw=1.2, label=label)
    right.axhline(0, color=INK, lw=0.6)
    right.set_xlim(1968, 2020)
    right.set_ylabel('cumulative $Y_t$, bp')
    right.legend(loc='upper left', fontsize=6.5, handlelength=1.6)
    right.set_title('Cumulative value of $Z$, 1968-2019', loc='left')
    fig.tight_layout()
    _save(fig, 'real_book10')


def figure_books(data):
    """Cumulative log net return of the four books (B and B + Z, rank and 10%), 1968-2019."""
    plt = _pyplot()
    history = data['history']
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    _axes(ax, grid='y')
    ax.axvspan(2005, 2020, color=BAND, lw=0, zorder=0)
    for book, (label, colour, _) in BOOKS.items():
        x = decimal_months(history.index.to_numpy())
        ax.plot(x, np.log1p(history[book]['q0']).cumsum(), color=colour, lw=1.0, ls='--', label=f'{label}, $B$')
        ax.plot(x, np.log1p(history[book]['q1']).cumsum(), color=colour, lw=1.3, label=f'{label}, $B$ and $Z$')
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xlim(1968, 2020)
    ax.set_ylabel('cumulative log net return')
    ax.legend(loc='upper left', fontsize=6.5, ncol=2, handlelength=1.8)
    ax.set_title('The books themselves: both constructions earn before 2000 and lose after 2005', loc='left')
    fig.tight_layout()
    _save(fig, 'real_book10_books')


def _signed(value, digits=1):
    return f'{value:+.{digits}f}'.replace('-', '$-$')


def table(data):
    """By period and book: mean of Y_t, one-sided 90% EWC bound and Bonferroni bound (bp per month),
    p-value, annualised Sharpe ratios of the two books and their turnover."""
    periods = data['periods']
    lines = ['\\begin{tabular}{@{}llrrrrrrr@{}}', '\\toprule',
             'period & book & mean & EWC 90\\% & Bonferroni & $p$ & SR $B$ & SR $B{+}Z$ & turnover \\\\',
             '\\midrule']
    for period in PERIODS:
        for book in BOOKS:
            r = periods[(periods.period == period) & (periods.book == book)]
            if r.empty:
                continue
            r = r.iloc[0]
            name = 'rank' if book == 'rank' else 'top/bottom 10\\%'
            lines.append(f'{period} & {name} & {_signed(BP * r.mean_y)} & {_signed(BP * r.ewc_low)} & '
                         f'{_signed(BP * r.ewc_low_bonferroni)} & {r.p_value:.2f} & {_signed(r.sharpe0, 2)} & '
                         f'{_signed(r.sharpe1, 2)} & {r.turnover1:.2f} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    _write('book10', lines)


def _renamed(draw, name, outputs):
    """Draw one figure of real_figures.py on other outputs and save it under another name."""
    import real_figures
    original = real_figures._save
    real_figures._save = lambda fig, _: original(fig, name)
    try:
        draw(outputs)
    finally:
        real_figures._save = original


def figures_like_the_final_run(ten=TEN):
    """The final run's series and bounds figures, for the 10% variant (evaluation 2005-2019)."""
    import real_figures
    outputs = real_figures.load(ten / 'top_bottom_10')
    _renamed(real_figures.series, 'real_book10_series', outputs)
    _renamed(real_figures.bounds, 'real_book10_bounds', outputs)


def main():
    data = load()
    figure(data)
    figure_books(data)
    table(data)
    figures_like_the_final_run()


if __name__ == '__main__':
    main()
