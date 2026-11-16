"""Guided tour of the synthetic panel: one figure, six panels, each answering one question.

Run: pixi run python scripts/tour_synthetic.py [--seed 0]   ->  report/figures/synthetic_tour.pdf
In code: tour(PanelParams(), Settings(), seed=0, path=...)

  A  How do features evolve?            b1 and z1 of one stock: slow AR(1) paths, gaps where z is missing
  B  What does the market do?           average stock return each month: calm months and volatile spikes
  C  Which features predict returns?    true loadings (only b1, b2, z1, z2) against what OLS recovers
  D  How hard is the prediction?        one month: next return against z1, a faint slope in noise; the
                                        share of return variance the true signal explains
  E  What does the pipeline produce?    Y_t when Z is useful and when it is useless (signal_scale = 0)
  F  When is Y_t dependent?             autocorrelation of Y_t, default panel against signal_vol = 1
Panels E and F run the pipeline three times (a few seconds each).
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from pipeline import by_month, run
from synthetic import PanelParams, simulate_panel

ROOT = Path(__file__).resolve().parents[1]
BASELINE, ADDITIONAL = '#1c5cab', '#e5813a'   # B features / Z features (validated pair)
REFERENCE = '#6b6a64'                         # the comparison case, drawn in grey
INK, MUTED, GRID = '#1a1a19', '#6b6a64', '#e4e3de'
LAGS = 12


def autocorrelations(y, lags=LAGS):
    """Sample autocorrelations of y at lags 1..lags (divisor n, as in the HAC estimator)."""
    d = np.asarray(y, dtype=float) - np.mean(y)
    return np.array([d[h:] @ d[:-h] / (d @ d) for h in range(1, lags + 1)])


def pipeline_y(params, settings, seed):
    """Y_t of the pipeline on one simulated panel, indexed by formation month."""
    panel, b, z = simulate_panel(params, seed)
    out = run(by_month(panel, b, z), settings)
    return pd.Series(out.y.to_numpy(), index=pd.PeriodIndex([str(m) for m in out.yyyymm], freq='M'))


def _style(ax, title):
    ax.set_title(title, fontsize=8.5, color=INK, loc='left')
    ax.tick_params(labelsize=7, colors=MUTED)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)


def tour(params=None, settings=None, seed=0, path=None):
    """Draw the six panels for the panel design `params` and the pipeline `settings`; return the
    numbers quoted in the notes (dict)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates
    import matplotlib.pyplot as plt

    p = PanelParams() if params is None else params
    settings = Settings() if settings is None else settings
    path = ROOT / 'report' / 'figures' / 'synthetic_tour.pdf' if path is None else path
    panel, b, z = simulate_panel(p, seed)
    month = pd.PeriodIndex([str(m) for m in panel.yyyymm.unique()], freq='M').to_timestamp()
    fig, axes = plt.subplots(3, 2, figsize=(7.5, 8.2))
    facts = {}

    # A: one stock's features over the first ten years.
    ax = axes[0, 0]
    stock = panel[panel.permno == panel.permno.iloc[0]].iloc[:120]
    when = pd.PeriodIndex([str(m) for m in stock.yyyymm], freq='M').to_timestamp()
    ax.plot(when, stock[b[0]], color=BASELINE, lw=1.5, label=f'{b[0]} (baseline)')
    ax.plot(when, stock[z[0]], color=ADDITIONAL, lw=1.5, label=f'{z[0]} (additional; gaps = missing)')
    ax.margins(y=0.3)
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
    ax.legend(fontsize=6.5, frameon=False, loc='upper left', ncol=2)
    ax.set_ylabel('feature value', fontsize=7, color=INK)
    _style(ax, 'A. Features drift slowly; 15% of Z is missing')
    facts['missing_z'] = float(panel[z].isna().mean().mean())

    # B: the market, seen through the average stock return of each month.
    ax = axes[0, 1]
    market = panel.groupby('yyyymm').target_ret_1m.mean().to_numpy()
    ax.plot(month, 100 * market, color=REFERENCE, lw=0.9)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_ylabel('average return next month (%)', fontsize=7, color=INK)
    _style(ax, 'B. A market shock shared by all stocks')
    facts['market_sd'] = float(market.std())

    # C: true loadings against an OLS fit on the whole panel (complete rows, month-demeaned returns).
    ax = axes[1, 0]
    full = panel.dropna(subset=b + z)
    excess = full.target_ret_1m - full.groupby('yyyymm').target_ret_1m.transform('mean')
    fitted = np.linalg.lstsq(full[b + z].to_numpy(), excess.to_numpy(), rcond=None)[0]
    true = p.loadings()
    x = np.arange(len(b + z))
    colours = [BASELINE] * len(b) + [ADDITIONAL] * len(z)
    ax.bar(x, 1e3 * true, color=colours, width=0.6, alpha=0.35, label='true loading')
    ax.scatter(x, 1e3 * fitted, color=colours, s=22, zorder=3, edgecolor='white', lw=0.6,
               label='recovered by OLS')
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, b + z, fontsize=6.5, color=MUTED)
    ax.set_ylabel(r'loading ($\times 10^{-3}$)', fontsize=7, color=INK)
    ax.legend(fontsize=6.5, frameon=False, loc='upper right')
    _style(ax, 'C. Only b1, b2, z1, z2 matter; OLS finds them')
    facts['max_ols_error'] = float(np.abs(fitted - true).max())

    # D: one month of the cross-section: the signal is a faint slope in a cloud of noise.
    ax = axes[1, 1]
    one = panel[panel.yyyymm == panel.yyyymm.iloc[len(panel) // 2]].dropna(subset=[z[0]])
    y_one = one.target_ret_1m - one.target_ret_1m.mean()
    ax.scatter(one[z[0]], 100 * y_one, s=8, color=ADDITIONAL, alpha=0.6, edgecolor='none')
    grid_z = np.linspace(one[z[0]].min(), one[z[0]].max(), 2)
    ax.plot(grid_z, 100 * true[len(b)] * grid_z, color=INK, lw=1.5)
    ax.annotate(f'true slope {true[len(b)]:.3f}', (grid_z[1], 100 * true[len(b)] * grid_z[1]),
                xytext=(-4, 8), textcoords='offset points', ha='right', fontsize=6.5, color=INK)
    # Share of the variance of month-demeaned returns explained by all four true loadings together.
    r2 = float(np.var(full[b + z].to_numpy() @ true) / np.var(excess))
    ax.text(0.02, 0.97, f'all four useful features together explain\n{100 * r2:.1f}% of the variance of returns',
            transform=ax.transAxes, va='top', fontsize=6.5, color=INK)
    ax.set_xlabel(f'{z[0]} at the end of the month ({len(one)} stocks, one month)', fontsize=7, color=INK)
    ax.set_ylabel('return next month, minus month mean (%)', fontsize=7, color=INK)
    _style(ax, 'D. The signal is a faint slope in the noise')
    facts['r2_true_signal'] = r2

    # E: the pipeline's Y_t when Z is useful and when it is useless.
    ax = axes[2, 0]
    useful = pipeline_y(p, settings, seed)
    useless = pipeline_y(replace(p, signal_scale=0.0), settings, seed)
    for series, colour, name in ((useless, REFERENCE, 'Z useless'), (useful, BASELINE, 'Z useful')):
        ax.plot(series.index.to_timestamp(), 1e3 * series, color=colour, lw=0.8, alpha=0.8,
                label=f'{name}: mean {1e3 * series.mean():.2f} (thick line)')
        ax.axhline(1e3 * series.mean(), color=colour, lw=2)
    ax.axhline(0, color=GRID, lw=1)
    ax.margins(y=0.25)
    ax.legend(fontsize=6.5, frameon=False, loc='upper left', ncol=2)
    ax.set_ylabel(r'$Y_t$ ($\times 10^{-3}$)', fontsize=7, color=INK)
    _style(ax, r'E. Pipeline output $Y_t$, with and without useful Z')
    facts |= {'mean_y_useful': float(useful.mean()), 'mean_y_useless': float(useless.mean()),
              'share_positive_useful': float((useful > 0).mean())}

    # F: dependence of Y_t: none by default, strong if the payoff of Z is persistent.
    ax = axes[2, 1]
    persistent = pipeline_y(replace(p, signal_vol=1.0), settings, seed)
    lags = np.arange(1, LAGS + 1)
    band = 2 / np.sqrt(len(useful))
    ax.axhspan(-band, band, color=GRID, alpha=0.7, lw=0)
    ax.bar(lags - 0.2, autocorrelations(useful), width=0.4, color=REFERENCE, label='default panel')
    ax.bar(lags + 0.2, autocorrelations(persistent), width=0.4, color=BASELINE,
           label='payoff of Z persistent (signal_vol = 1)')
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(lags, [str(h) for h in lags], fontsize=7, color=MUTED)
    ax.set_xlabel('lag (months)', fontsize=7, color=INK)
    ax.set_ylabel(r'autocorrelation of $Y_t$', fontsize=7, color=INK)
    ax.set_ylim(-0.35, None)
    ax.legend(fontsize=6.5, frameon=False, loc='lower right', title='grey band: noise level',
              title_fontsize=6.5)
    _style(ax, r'F. When is $Y_t$ dependent over time?')
    facts |= {'acf1_default': float(autocorrelations(useful)[0]),
              'acf1_persistent': float(autocorrelations(persistent)[0])}

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return facts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seed', type=int, default=0)
    facts = tour(seed=parser.parse_args().seed)
    print('Saved report/figures/synthetic_tour.pdf')
    for name, value in facts.items():
        print(f'  {name}: {value:.5f}')


if __name__ == '__main__':
    main()
