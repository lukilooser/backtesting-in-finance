"""Figure of the momentum sign check (scripts/momentum_sign.py).

Run: pixi run python scripts/real_momentum_figures.py   -> report/figures/final/real_momentum.pdf

Read from report/results/momentum_sign/months.csv (committed outputs, no licensed data); nothing is
re-estimated. The style is that of report_figures.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from real_figures import BAND, INK, INK_2, STYLE, WIDTH, _axes, _pyplot, _save

ROOT = Path(__file__).resolve().parents[1]
MOMENTUM = ROOT / 'report' / 'results' / 'momentum_sign'
FIXED, MODEL = STYLE['ewc'][1], STYLE['sn'][1]


def load(folder=MOMENTUM):
    return pd.read_csv(folder / 'months.csv')


def decimal_months(yyyymm):
    yyyymm = np.asarray(yyyymm)
    return yyyymm // 100 + (yyyymm % 100 - 0.5) / 12


def figure(months):
    """Top: cumulative log gross return of the fixed momentum book and of the one-feature model's book,
    shaded where the model bets against momentum. Bottom: rank correlation of the B prediction with Mom12m."""
    plt = _pyplot()
    x = decimal_months(months.yyyymm)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(WIDTH, 4.2), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    _axes(top, grid='y')
    top.fill_between(x, 0, 1, where=(months.slope < 0).to_numpy(), transform=top.get_xaxis_transform(), color=BAND,
                     lw=0, step='mid', label='model bets against momentum')
    top.plot(x, np.log1p(months.gross_fixed).cumsum(), color=FIXED, lw=1.3, label='always long past winners')
    top.plot(x, np.log1p(months.gross_model).cumsum(), color=MODEL, lw=1.3, label='ridge with momentum only')
    top.axhline(0, color=INK, lw=0.6)
    top.set_ylabel('cumulative log return\nbefore costs')
    top.legend(loc='upper left', fontsize=6.5, handlelength=1.6)
    top.set_title('After 2005 the rolling model often bets against momentum, at the wrong times', loc='left')
    _axes(bottom, grid='y')
    corr = months.set_index('yyyymm').b_corr_feature
    bottom.plot(x, corr.to_numpy(), color=INK_2, lw=0.5, alpha=0.5)
    bottom.plot(x, corr.rolling(12).mean().to_numpy(), color=INK, lw=1.2, label='12-month mean')
    bottom.axhline(0, color=INK, lw=0.6)
    bottom.set_ylabel('B book vs\nmomentum (corr.)')
    bottom.legend(loc='lower left', fontsize=6.5, handlelength=1.6)
    bottom.set_xlim(1968, 2020)
    fig.tight_layout()
    _save(fig, 'real_momentum')


def main():
    figure(load())


if __name__ == '__main__':
    main()
