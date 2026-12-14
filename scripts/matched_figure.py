"""One figure, the same three panels for a synthetic design (truth known) and for the real data.

Run: pixi run python scripts/matched_figure.py [--design signal_1]
Output: report/figures/tuning/matched.pdf (bounds of the stored panels cached in data/results/tuning/)

Rows: Level 2 synthetic panels (data/results/level2_ys.npz, theta* from level2_oracle.csv) and the final run
on real data (report/results/final/y_series.csv). Columns: (a) cumulative Y_t, (b) one-sided 90% lower
bounds of the five Part 0 methods (synthetic: one dot per panel, and the share of bounds below theta*,
i.e. the coverage; real: the bounds of the one series), (c) autocorrelation of Y_t.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from decision import interval_report
from report_figures import INK, MUTED, STYLE, WIDTH, _axes, _pyplot

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
OUT = ROOT / 'report' / 'figures' / 'tuning'
METHODS = {'EWC': 'ewc', 'self-normalised': 'sn', 'HAC (Andrews)': 'andrews', 'block bootstrap': 'boot',
           'naive': 'naive'}
SHORT = {'ewc': 'EWC\n(main)', 'sn': 'SN', 'andrews': 'HAC', 'boot': 'boot-\nstrap', 'naive': 'naive'}
# Persistence, not "long memory": the payoff drifts as an AR(1), so the autocorrelations of Y_t decay
# geometrically (summable), only slowly.
DESIGN_TITLE = {'iid': 'constant payoff of $Z$ (weak persistence)',
                'signal_1': 'drifting payoff of $Z$ (strong persistence)',
                'signal_2': 'strongly drifting payoff of $Z$'}
LAGS = 12


def synthetic_bounds(design):
    """Bounds of every method on every stored panel of `design` (cached: the bootstrap is slow)."""
    path = RESULTS / 'tuning' / f'matched_bounds_{design}.csv'
    if path.exists():
        return pd.read_csv(path)
    ys = np.load(RESULTS / 'level2_ys.npz')[design]
    rows = [interval_report(y, Settings()).assign(panel=i) for i, y in enumerate(ys)]
    table = pd.concat(rows, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def acf(y, lags=LAGS):
    y = np.asarray(y) - np.mean(y)
    return np.array([np.dot(y[:-k], y[k:]) / np.dot(y, y) for k in range(1, lags + 1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--design', default='signal_1', choices=list(DESIGN_TITLE))
    design = parser.parse_args().design
    ys = np.load(RESULTS / 'level2_ys.npz')[design]
    theta = float(pd.read_csv(RESULTS / 'level2_oracle.csv').set_index('design').theta[design])
    bounds = synthetic_bounds(design)
    real = pd.read_csv(ROOT / 'report' / 'results' / 'final' / 'y_series.csv').y.to_numpy()
    real_bounds = interval_report(real, Settings()).set_index('method').low

    plt = _pyplot()
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.25), gridspec_kw={'width_ratios': [1.15, 1.25, 0.8]})
    bp = 1e4
    months = np.arange(1, ys.shape[1] + 1)

    # (a) cumulative Y_t.
    ax = axes[0, 0]
    for y in ys[:25]:
        ax.plot(months, bp * np.cumsum(y) / 100, color=MUTED, lw=0.5, alpha=0.6)
    ax.plot(months, bp * theta * months / 100, color=INK, lw=1.3, label=r'$\theta^* t$ (truth)')
    ax.set_ylabel('cumulative (%)')
    ax.legend(loc='upper left')
    ax = axes[1, 0]
    ax.plot(months, bp * np.cumsum(real) / 100, color=STYLE['ewc'][1], lw=1.3)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylabel('cumulative (%)')
    ax.set_xlabel('measured month')

    # (b) lower bounds by method.
    ax = axes[0, 1]
    rng = np.random.default_rng(0)
    for i, (name, key) in enumerate(METHODS.items()):
        low = bp * bounds[bounds.method == name].low.to_numpy()
        ax.scatter(i + rng.uniform(-0.25, 0.25, len(low)), low, s=2, color=STYLE[key][1], alpha=0.35, lw=0)
        cover = np.mean(low < bp * theta)
        ax.annotate(f'{100 * cover:.0f}%', (i, 1), xycoords=('data', 'axes fraction'), xytext=(0, -2),
                    textcoords='offset points', ha='center', va='top', fontsize=6.8, color=INK,
                    fontweight='bold' if key == 'ewc' else 'normal')
    ax.axhline(bp * theta, color=INK, lw=1.0)
    ax.annotate(r'$\theta^*$', (len(METHODS) - 0.45, bp * theta), xytext=(0, 2), textcoords='offset points',
                fontsize=7, color=INK)
    ax.set_ylabel('lower bound (bp/month)')
    ax.set_xticks(range(len(METHODS)), [SHORT[k] for k in METHODS.values()], fontsize=6.5)
    top = np.nanpercentile(bp * bounds.low, 99.5)
    ax.set_ylim(top=top + 0.22 * (top - np.nanpercentile(bp * bounds.low, 0.5)))
    ax = axes[1, 1]
    for i, (name, key) in enumerate(METHODS.items()):
        ax.plot(i, bp * real_bounds[name], marker=STYLE[key][2], color=STYLE[key][1], ms=6, lw=0)
        ax.plot([i, i], [bp * real_bounds[name], bp * real.mean()], color=STYLE[key][1], lw=1.4)
    ax.axhline(0, color=INK, lw=1.0)
    ax.axhline(bp * real.mean(), color=MUTED, lw=0.7, ls=(0, (3, 2)))
    ax.annotate(r'$\bar Y$', (-0.45, bp * real.mean()), xytext=(0, 2), textcoords='offset points', fontsize=7,
                color=MUTED)
    ax.set_ylabel('lower bound (bp/month)')
    ax.set_xticks(range(len(METHODS)), [SHORT[k] for k in METHODS.values()], fontsize=6.5)
    ax.set_xlim(-0.6, len(METHODS) - 0.4)

    # (c) autocorrelation.
    lags = np.arange(1, LAGS + 1)
    synthetic_acf = np.mean([acf(y) for y in ys], axis=0)
    for ax, values, label in ((axes[0, 2], synthetic_acf, 'mean over panels'), (axes[1, 2], acf(real), None)):
        ax.bar(lags, values, color=MUTED if label else STYLE['ewc'][1], width=0.7)
        ax.axhline(0, color=INK, lw=0.6)
        band = 1.96 / np.sqrt(len(real))
        ax.axhspan(-band, band, color='#f0efec', lw=0, zorder=0)
        ax.set_ylim(-0.25, 0.35)
        ax.set_ylabel('autocorrelation')
    axes[1, 2].set_xlabel('lag (months)')

    titles = [['(a) cumulative $Y_t$', '(b) bounds of 500 panels: % below $\\theta^*$', '(c) dependence'],
              ['(a) cumulative $Y_t$', '(b) bounds of the one real series', '(c) dependence']]
    for r in range(2):
        for c in range(3):
            axes[r, c].set_title(titles[r][c], loc='left')
            _axes(axes[r, c])
    # Level 3 in the report's naming (Level 2 in the notes): the full pipeline on synthetic panels.
    fig.text(0.0, 1.0, f'Synthetic: Level 3 pipeline, {DESIGN_TITLE[design]}, truth known', fontsize=8.5,
             fontweight='bold', ha='left', va='bottom')
    fig.text(0.0, 0.468, 'Real: S&P 500, 2005–2019, truth unknown', fontsize=8.5, fontweight='bold',
             ha='left', va='bottom')
    fig.tight_layout(h_pad=3.4, w_pad=1.0)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'matched.pdf')
    print(f'Saved {(OUT / "matched.pdf").relative_to(ROOT)}')


if __name__ == '__main__':
    main()
