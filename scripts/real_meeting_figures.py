"""Six summary figures of the checks made after the final run, for the tutors' meeting of 7 December 2026.

Run: pixi run python scripts/real_meeting_figures.py
     -> report/figures/final/real_signals_periods.pdf, real_vs_noise.pdf, real_costs.pdf, real_by_year.pdf,
        real_scale.pdf and real_momentum_gain.pdf

Everything is read from the committed outputs in report/results/ (final, sanity, momentum_sign, ta_variants,
half_scale_fair); no licensed data and no model is refitted. Two figures compute one-sided 90% EWC bounds
(inference.ewc_ci, nu = 8, the Part 0 rule) on differences of committed monthly books.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from inference import ewc_ci
from real_figures import INK, INK_2, STYLE, WIDTH, _axes, _pyplot, _save

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'report' / 'results'
BP = 1e4
EARLY, LATE = ('1968-1999', (196801, 199912)), ('2005-2019', (200501, 201912))
C_EARLY, C_LATE = STYLE['ewc'][1], STYLE['sn'][1]
COST = 10 / 1e4          # 10 bp per unit of traded weight (Settings().cost_bps)


def load(results=RESULTS):
    return {'final': pd.read_csv(results / 'final' / 'y_series.csv'),
            'books': pd.read_csv(results / 'sanity' / 'ladder_books.csv', index_col=0),
            'ladder': pd.read_csv(results / 'sanity' / 'ladder.csv'),
            'signals': pd.read_csv(results / 'sanity' / 'single_features.csv'),
            'momentum': pd.read_csv(results / 'momentum_sign' / 'months.csv'),
            'ta': pd.read_csv(results / 'ta_variants' / 'variants.csv'),
            'fair': pd.read_csv(results / 'half_scale_fair' / 'variants.csv')}


def lower_bound(y):
    return float(ewc_ci(np.asarray(y), df=8, level=0.90, sided='lower').low)


def _dot_bar(ax, y, mean, low, colour, marker='o'):
    ax.plot([low, mean], [y, y], color=colour, lw=1.6)
    ax.plot([low, low], [y - 0.15, y + 0.15], color=colour, lw=1.6)
    ax.plot(mean, y, marker=marker, color=colour, ms=5.5, mec='white', mew=0.6, ls='none')


def signals_periods(data):
    """t-statistic of each classic signal sorted without any model, before 2000 and after 2005."""
    plt = _pyplot()
    s = data['signals']
    features = list(dict.fromkeys(s.feature))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    _axes(ax, grid='x')
    for k, (period, colour, shift) in enumerate([(EARLY[0], C_EARLY, 0.18), (LATE[0], C_LATE, -0.18)]):
        t = s[s.period == period].set_index('feature').t.reindex(features)
        ax.barh(np.arange(len(features))[::-1] + shift, t.to_numpy(), height=0.34, color=colour, label=period)
    for x in (-1.645, 1.645):
        ax.axvline(x, color=INK_2, lw=0.6, ls=':')
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(np.arange(len(features))[::-1], features)
    ax.set_xlabel('$t$-statistic of the long-short book sorted on the signal (no model, no cost)')
    ax.legend(loc='lower right', fontsize=6.5)
    ax.set_title('Momentum and short-term reversal worked before 2000; after 2005 no classic signal does (S&P 500)', loc='left')
    fig.tight_layout()
    _save(fig, 'real_signals_periods')


VS_NOISE = {'one_feature': 'momentum only', 'classic': '8 classic signals', 'price_b': 'B (42 Price features)',
            'price_b_z': 'B and Z (64 features)', 'noise_oracle': 'next-month return (leak)'}


def vs_noise_rows(data):
    """Y_t of each book against the noise book: mean and one-sided 90% EWC bound, by period (bp per month)."""
    books, rows = data['books'], []
    for book in [*VS_NOISE, 'price_b_z vs price_b']:
        aug, base = ('price_b_z', 'price_b') if book == 'price_b_z vs price_b' else (book, 'noise')
        for period, (lo, hi) in (EARLY, LATE):
            part = books[(books.index >= lo) & (books.index <= hi)]
            y = np.log1p(part[aug]) - np.log1p(part[base])
            rows.append({'book': book, 'period': period, 'mean': BP * y.mean(), 'low': BP * lower_bound(y)})
    return pd.DataFrame(rows)


def vs_noise(data):
    plt = _pyplot()
    rows = vs_noise_rows(data)
    shown = [b for b in VS_NOISE if b != 'noise_oracle'] + ['price_b_z vs price_b']
    labels = [VS_NOISE.get(b, 'Z added to B (the final run)') for b in shown]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    _axes(ax, grid='x')
    for i, book in enumerate(shown):
        for period, colour, shift, marker in ((EARLY[0], C_EARLY, 0.17, 'o'), (LATE[0], C_LATE, -0.17, 's')):
            r = rows[(rows.book == book) & (rows.period == period)].iloc[0]
            _dot_bar(ax, len(shown) - 1 - i + shift, r['mean'], r['low'], colour, marker)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(np.arange(len(shown))[::-1], labels)
    ax.set_xlabel('gain over a book built on one pure-noise feature, bp of log utility per month')
    handles = [plt.Line2D([], [], color=c, marker=m, lw=1.6, label=p)
               for p, c, m in ((EARLY[0], C_EARLY, 'o'), (LATE[0], C_LATE, 's'))]
    ax.legend(handles=handles, loc='lower right', fontsize=6.5)
    ax.set_title('Useful features against a useless one: a clear gain before 2000, none after 2005', loc='left')
    fig.tight_layout()
    _save(fig, 'real_vs_noise')


def costs_rows(data):
    """2005-2019, % per month: gross return, cost and net return of each book."""
    m = data['momentum']
    m = m[(m.yyyymm >= LATE[1][0]) & (m.yyyymm <= LATE[1][1])]
    books = data['books']
    noise = books.noise[(books.index >= LATE[1][0]) & (books.index <= LATE[1][1])]
    turnover_noise = float(data['ladder'].query("book == 'noise'").turnover.iloc[0])
    rows = [{'book': 'noise feature', 'net': noise.mean(), 'cost': COST * turnover_noise}]
    for key, label in (('fixed', 'always long past winners'), ('model', 'ridge, momentum only'),
                       ('b', 'ridge, B (final run)')):
        rows.append({'book': label, 'net': m[f'net_{key}'].mean(), 'cost': COST * m[f'turnover_{key}'].mean()})
    table = pd.DataFrame(rows)
    table['gross'] = table.net + table.cost
    return table


def costs(data):
    plt = _pyplot()
    table = costs_rows(data)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    _axes(ax, grid='x')
    y = np.arange(len(table))[::-1]
    ax.barh(y + 0.2, 100 * table.gross, height=0.36, color=C_EARLY, label='before costs')
    ax.barh(y - 0.2, 100 * table.net, height=0.36, color=C_LATE, label='after costs (10 bp per unit traded)')
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [f'{r.book}\n(costs {100 * r.cost:.2f}%)' for _, r in table.iterrows()])
    ax.set_xlabel('mean return, % per month, 2005-2019')
    ax.legend(loc='upper left', fontsize=6.5)
    ax.set_title('Costs are not the problem: the books lose before costs, the noise book only pays costs',
                 loc='left')
    fig.tight_layout()
    _save(fig, 'real_costs')


def by_year(data):
    """Y_t of the final run summed by calendar year, bp."""
    plt = _pyplot()
    f = data['final']
    year = (f.yyyymm // 100).to_numpy()
    sums = pd.Series(BP * f.y.to_numpy()).groupby(year).sum()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    _axes(ax, grid='y')
    ax.bar(sums.index, sums.to_numpy(), color=[C_EARLY if v >= 0 else C_LATE for v in sums], width=0.7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(sums.index, [str(v) for v in sums.index], rotation=0, fontsize=6.5)
    ax.set_ylabel('sum of $Y_t$ over the year, bp')
    ax.set_title(f'Value of Z year by year in the final run: {int((sums > 0).sum())} years up, '
                 f'{int((sums < 0).sum())} down', loc='left')
    fig.tight_layout()
    _save(fig, 'real_by_year')


def scale(data):
    """Final run, tutors' [-0.5, 0.5] scale, and the same scale with the penalty grid divided by 12."""
    plt = _pyplot()
    final = data['final'].y
    ta = data['ta'].set_index('variant')
    fair = data['fair'].set_index('variant').loc['half_scale_fair']
    rows = [('final run (unit variance)', BP * final.mean(), BP * lower_bound(final)),
            ('[-0.5, 0.5] scale, same penalties', BP * ta.loc['half_scale', 'mean_y'], BP * ta.loc['half_scale', 'ewc_low']),
            ('[-0.5, 0.5] scale, penalties / 12', BP * fair.mean_y, BP * fair.ewc_low)]
    fig, ax = plt.subplots(figsize=(WIDTH, 1.8))
    _axes(ax, grid='x')
    for i, (label, mean, low) in enumerate(rows):
        _dot_bar(ax, len(rows) - 1 - i, mean, low, C_EARLY if i != 1 else C_LATE)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(np.arange(len(rows))[::-1], [r[0] for r in rows])
    ax.set_xlabel('value of Z: mean and one-sided 90% EWC lower bound, bp per month')
    ax.set_title('The feature scale only acts through the ridge penalty', loc='left')
    fig.tight_layout()
    _save(fig, 'real_scale')


GAINS = [('price_b_z', 'one_feature', 'B and Z vs momentum only'),
         ('price_b', 'one_feature', 'B vs momentum only'),
         ('all_predictors', 'one_feature', 'every predictor (189) vs momentum only'),
         ('price_b_z', 'price_b', 'Z added to B (the final run)')]
GAIN_PERIODS = [('1968-1999', (196801, 199912), STYLE['ewc'][1], 'o'),
                ('2005-2019', (200501, 201912), STYLE['sn'][1], 's'),
                ('1968-2019', (196801, 201912), STYLE['hac'][1], 'D')]


def gain_rows(data):
    """Y_t of each richer book against a poorer one (log utility): mean and two-sided 80% EWC interval,
    whose lower end is the one-sided 90% bound of the Part 0 rule (bp per month), and the one-sided p-value."""
    books, rows = data['books'], []
    for aug, base, label in GAINS:
        for period, (lo, hi), _, _ in GAIN_PERIODS:
            part = books[(books.index >= lo) & (books.index <= hi)]
            y = (np.log1p(part[aug]) - np.log1p(part[base])).to_numpy()
            ci = ewc_ci(y, df=8, level=0.80, sided='two')
            rows.append({'gain': label, 'period': period, 'months': len(y), 'mean': BP * y.mean(),
                         'low': BP * ci.low, 'high': BP * ci.high})
    return pd.DataFrame(rows)


def momentum_gain(data):
    """Is a richer model significantly better than the one-feature momentum model?"""
    plt = _pyplot()
    rows = gain_rows(data)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    _axes(ax, grid='x')
    shifts = (0.24, 0.0, -0.24)
    for i, (_, _, label) in enumerate(GAINS):
        for (period, _, colour, marker), shift in zip(GAIN_PERIODS, shifts):
            r = rows[(rows.gain == label) & (rows.period == period)].iloc[0]
            y = len(GAINS) - 1 - i + shift
            ax.plot([r.low, r.high], [y, y], color=colour, lw=1.6)
            ax.plot(r['mean'], y, marker=marker, color=colour, ms=5, mec='white', mew=0.6, ls='none')
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(np.arange(len(GAINS))[::-1], [g[2] for g in GAINS])
    ax.set_xlabel('gain in log utility, bp per month: mean and two-sided 80% EWC interval '
                  '(left end = one-sided 90% bound)')
    handles = [plt.Line2D([], [], color=c, marker=m, lw=1.6, label=p) for p, _, c, m in GAIN_PERIODS]
    ax.legend(handles=handles, loc='lower right', fontsize=6.5)
    ax.set_title('Gain over the momentum-only model: clear before 2000; after 2005 only with all 189 predictors', loc='left')
    fig.tight_layout()
    _save(fig, 'real_momentum_gain')


def main():
    data = load()
    for draw in (signals_periods, vs_noise, costs, by_year, scale, momentum_gain):
        draw(data)


if __name__ == '__main__':
    main()
