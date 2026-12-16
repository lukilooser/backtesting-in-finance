"""Figure of the larger-universe check (report/tuning.md): S&P 500 against all US stocks.

Run: pixi run python scripts/tuning_figures.py   (after scripts/tuning.py E4 E8 E10)
Output: report/figures/tuning/universe.pdf

(a) cumulative Y_t over 1990-2019, (b) mean Y_t and its one-sided 90% EWC lower bound by period,
(c) mean absolute rank IC of each feature group with next month's excess return, 2005-2019.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from inference import ewc_ci
from report_figures import INK, INK_2, MUTED, WIDTH, _axes, _pyplot

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'data' / 'results' / 'tuning'
OUT = ROOT / 'report' / 'figures' / 'tuning'
# The first two validated categorical slots of report_figures.STYLE, in their fixed order.
UNIVERSES = {'sp500': ('S&P 500 (~500 stocks)', '#2a78d6', 'o'), 'all': ('All US stocks ≥ $5 (~4,000)', '#eb6834', 's')}


def series():
    """Y_t of the rank-weighted 1990-2019 run of each universe."""
    return {'sp500': pd.read_csv(RUNS / 'E8_rank_1990-2019.csv'), 'all': pd.read_csv(RUNS / 'E10b_universe_1990-2019.csv')}


def period_rows():
    """(universe, period, mean, bound, post_hoc) in % per month. Planned runs where they exist; the all-stocks
    1990-2004 value is the first half of the 1990-2019 run (a split made after seeing it)."""
    full = series()
    cells = {('sp500', '1990–2004'): (pd.read_csv(RUNS / 'E8_rank_1990-2004.csv').y, False),
             ('sp500', '2005–2019'): (pd.read_csv(RUNS / 'E8_rank_2005-2019.csv').y, False),
             ('sp500', '1990–2019'): (full['sp500'].y, False),
             ('all', '1990–2004'): (full['all'].y[full['all'].yyyymm < 200501], True),
             ('all', '2005–2019'): (pd.read_csv(RUNS / 'E10a_universe_2005-2019.csv').y, False),
             ('all', '1990–2019'): (full['all'].y, False)}
    rows = []
    for (u, period), (y, post_hoc) in cells.items():
        ci = ewc_ci(y.to_numpy(), df=8, level=0.90, sided='lower')
        rows.append((u, period, 100 * y.mean(), 100 * ci.low, post_hoc))
    return rows


def information():
    """Mean |IC| and the number of features with |t| > 2, per group and universe (2005-2019)."""
    out = {}
    for u, name in (('sp500', 'information.csv'), ('all', 'E10c_information.csv')):
        ic = pd.read_csv(RUNS / name)
        ic['group'] = ic.group.replace({'Z Analyst': 'Z analyst', 'Z Event': 'Z event', 'B': 'B price'})
        out[u] = ic.groupby('group').agg(abs_ic=('mean_ic', lambda s: s.abs().mean()),
                                         significant=('t_naive', lambda s: int((s.abs() > 2).sum())),
                                         features=('feature', 'size'))
    return out


def main():
    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35), gridspec_kw={'width_ratios': [1.25, 1.1, 0.9]})

    ax = axes[0]
    for u, out in series().items():
        label, colour, _ = UNIVERSES[u]
        dates = pd.to_datetime(out.yyyymm.astype(str), format='%Y%m')
        ax.plot(dates, 100 * out.y.cumsum(), color=colour, lw=1.4, label=label)
    ax.axhline(0, color=INK, lw=0.6)
    ax.axvline(pd.Timestamp('2005-01-01'), color=MUTED, lw=0.7, ls=(0, (3, 2)))
    ax.annotate('2005', (pd.Timestamp('2005-01-01'), 0), xycoords=('data', 'axes fraction'), xytext=(3, 3),
                textcoords='offset points', fontsize=6.5, color=MUTED)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator(10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_ylabel('cumulative gain from Z (%)')
    ax.set_title('(a) Gain from Z adds up before 2005', loc='left')
    _axes(ax)

    ax = axes[1]
    rows = period_rows()
    periods = ['1990–2004', '2005–2019', '1990–2019']
    for u, period, mean, low, post_hoc in rows:
        _, colour, marker = UNIVERSES[u]
        x = periods.index(period) + (-0.14 if u == 'sp500' else 0.14)
        ax.plot([x, x], [low, mean], color=colour, lw=2.2, solid_capstyle='butt')
        ax.plot([x - 0.07, x + 0.07], [low, low], color=colour, lw=1.4)
        ax.plot(x, mean, marker=marker, color=colour, markersize=5, markerfacecolor='white' if post_hoc else colour)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(3), [p.replace('–', '–\n') for p in periods])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel('% per month')
    ax.set_title('(b) Mean gain and 90% lower bound', loc='left')
    ax.annotate('buy if the bar\nends above 0', (2.48, ax.get_ylim()[1]), ha='right', va='top', fontsize=6.3,
                color=INK_2)
    _axes(ax)

    ax = axes[2]
    info = information()
    groups = ['B price', 'Z analyst', 'Z event']
    for i, u in enumerate(('sp500', 'all')):
        _, colour, _ = UNIVERSES[u]
        values = info[u].loc[groups]
        x = np.arange(3) + (i - 0.5) * 0.36
        ax.bar(x, 100 * values.abs_ic, width=0.34, color=colour, edgecolor='white', linewidth=0.8)
    counts = [f"{g}\n{int(info['sp500'].significant[g])} vs {int(info['all'].significant[g])}\nof "
              f"{int(info['all'].features[g])}" for g in groups]
    ax.set_xticks(range(3), counts, fontsize=6.3)
    ax.set_ylabel('mean absolute rank IC (%)')
    ax.set_title('(c) Information, 2005–2019', loc='left')
    _axes(ax)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker=m, lw=1.4, markersize=5, label=lab) for lab, c, m in UNIVERSES.values()]
    handles.append(Line2D([], [], color=MUTED, marker='o', lw=0, markersize=5, markerfacecolor='white',
                          label='hollow: half of the 1990–2019 run (split after the fact)'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.8,
               columnspacing=1.4, borderaxespad=0)
    fig.text(0.0, -0.06, 'Same B (price signals) and Z (analyst and event signals), rolling 60-month ridge, rank '
             'weights, 10 bp costs. (c): under each group, features with |t| > 2 on the S&P 500 vs all stocks.',
             fontsize=6.3, color=INK_2, ha='left', va='top', transform=fig.transFigure)
    fig.tight_layout(w_pad=1.6)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'universe.pdf')
    print(f'Saved {(OUT / "universe.pdf").relative_to(ROOT)}')


if __name__ == '__main__':
    main()
