"""Sensitivity of the estimate to influential dates (statement, Section 3.3.3).

Run: pixi run python scripts/sensitivity.py [--synthetic] [--tail-df 3] [--signal-scale 0.3] [--block 12]
     -> data/results/sensitivity_<name>.csv and report/figures/sensitivity_<name>.pdf
     (--tail-df / --signal-scale simulate a synthetic panel with Student-t shocks / a weaker Z and run
     the pipeline on it first; seed 0)
In code: block_deletion(y, block=12)   ->  one row per deleted block of consecutive dates
         summary(y, block=12)          ->  the headline diagnostics as a dict

A few unusual dates may dominate Y_bar, and persistent volatility makes Omega hard to estimate. Three
diagnostics, none of which changes the target theta*:
  * block deletion: drop each block of `block` consecutive dates (a year by default), recompute the
    estimate and its interval, and flag the blocks whose removal changes the decision (interval above
    0, below 0, or containing 0). Whole blocks rather than single dates, because Y_t is dependent;
  * delete-a-block jackknife standard error (Kuensch 1989), a check on the HAC and self-normalised scales
    that uses no bandwidth: se^2 = (b - 1) / b * sum_j (theta_(-j) - mean_j theta_(-j))^2;
  * the most extreme single dates and a trimmed mean, to see whether a few months drive Y_bar.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from inference import ewc_ci, hac_ci, naive_ci, self_normalised_ci

ROOT = Path(__file__).resolve().parents[1]
TWO_SIDED = Settings().two_sided_level   # Part 0: two-sided level (lower end = one-sided 90%)
# The Part 0 main interval (EWC with the agreed number of terms) first, then two robustness intervals.
METHODS = {'ewc': lambda y, level=TWO_SIDED: ewc_ci(y, df=Settings().ewc_terms, level=level),
           'self_norm': self_normalised_ci,
           'hac_andrews': lambda y, level=TWO_SIDED: hac_ci(y, 'andrews', level)}


def decision(ci):
    """'positive' if the interval lies above 0, 'negative' if below, else 'undecided'."""
    return 'positive' if ci.low > 0 else 'negative' if ci.high < 0 else 'undecided'


def blocks(n, block):
    """Consecutive non-overlapping blocks [(start, stop), ...] of `block` dates; the last may be shorter."""
    if not 1 <= block < n:
        raise ValueError(f'block must satisfy 1 <= block < n = {n}, got {block}')
    return [(start, min(start + block, n)) for start in range(0, n, block)]


def block_deletion(y, block=12, method='self_norm', level=TWO_SIDED, dates=None):
    """One row per block: its dates, the estimate and interval without it, the change in the estimate
    (also relative to the half-width of the full interval), and whether the decision changes."""
    y = np.asarray(y, dtype=float)
    dates = np.arange(len(y)) if dates is None else np.asarray(dates)
    interval = METHODS[method]
    full = interval(y, level=level)
    half_width = full.width / 2
    rows = []
    for j, (start, stop) in enumerate(blocks(len(y), block)):
        kept = np.r_[y[:start], y[stop:]]
        ci = interval(kept, level=level)
        change = ci.estimate - full.estimate
        rows.append({'block': j, 'first': dates[start], 'last': dates[stop - 1], 'n_dropped': stop - start,
                     'estimate': ci.estimate, 'low': ci.low, 'high': ci.high, 'change': change,
                     'change_half_widths': change / half_width if half_width > 0 else np.nan,
                     'decision': decision(ci), 'flips': decision(ci) != decision(full)})
    return pd.DataFrame(rows)


def block_jackknife_se(y, block=12):
    """Delete-a-block jackknife standard error of Y_bar, over the full blocks of `block` dates.

    Leftover dates (n mod block) stay in every replicate. Needs at least 2 full blocks.
    """
    y = np.asarray(y, dtype=float)
    b = len(y) // block
    if b < 2:
        raise ValueError(f'need at least 2 full blocks of {block} dates, got n = {len(y)}')
    total, n = y.sum(), len(y)
    deleted = np.array([(total - y[j * block:(j + 1) * block].sum()) / (n - block) for j in range(b)])
    return float(np.sqrt((b - 1) / b * ((deleted - deleted.mean()) ** 2).sum()))


def trimmed_mean(y, share=0.05):
    """Mean after dropping the floor(share n) smallest and largest values."""
    y = np.sort(np.asarray(y, dtype=float))
    cut = int(np.floor(share * len(y)))
    if 2 * cut >= len(y):
        raise ValueError('share too large: nothing left to average')
    return float(y[cut:len(y) - cut].mean())


def extreme_dates(y, dates=None, top=5):
    """The `top` dates with the largest |Y_t - Y_bar|; 'shift' is how much each moves Y_bar (removing it
    changes Y_bar by -shift)."""
    y = np.asarray(y, dtype=float)
    dates = np.arange(len(y)) if dates is None else np.asarray(dates)
    deviation = y - y.mean()
    order = np.argsort(-np.abs(deviation))[:top]
    return pd.DataFrame({'date': dates[order], 'y': y[order], 'shift': deviation[order] / (len(y) - 1)})


def summary(y, block=12, level=TWO_SIDED):
    """Headline diagnostics: full intervals, the largest block effect, flips, the three se's, trimmed mean."""
    y = np.asarray(y, dtype=float)
    out = {'n': len(y), 'mean': float(y.mean()), 'trimmed_mean_5pct': trimmed_mean(y, 0.05),
           'se_naive': naive_ci(y).se, 'se_hac_andrews': hac_ci(y, 'andrews').se,
           'se_block_jackknife': block_jackknife_se(y, block)}
    for method, interval in METHODS.items():
        table = block_deletion(y, block, method, level)
        full = interval(y, level=level)
        biggest = table.loc[table.change.abs().idxmax()]
        out |= {f'{method}_low': full.low, f'{method}_high': full.high, f'{method}_decision': decision(full),
                f'{method}_flips': int(table.flips.sum()), f'{method}_max_change_half_widths':
                float(biggest.change_half_widths), f'{method}_most_influential_block': int(biggest.block)}
    return out


def plot(y, dates, table, path, block=12):
    """Top: Y_t with its rolling `block`-date mean and the full-sample mean. Bottom: the estimate without
    each block, with its interval (the Part 0 main interval in main()); blocks whose removal changes the
    decision are filled."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ink, muted, grid, blue, orange = '#1a1a19', '#6b6a64', '#e4e3de', '#2a78d6', '#eb6834'
    y = np.asarray(y, dtype=float)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.5, 4.6), gridspec_kw={'height_ratios': [1.2, 1]})
    t = np.arange(len(y))
    top.plot(t, 1e3 * y, color='#86b6ef', lw=1, label='$Y_t$')
    top.plot(t, 1e3 * pd.Series(y).rolling(block).mean(), color=blue, lw=2, label=f'{block}-date mean')
    top.axhline(1e3 * y.mean(), color=ink, lw=1, ls='--', label=r'$\bar Y$')
    top.axhline(0, color=muted, lw=0.8)
    top.set_ylabel(r'$Y_t$ ($\times 10^{-3}$)', fontsize=8, color=ink)
    top.legend(fontsize=7, frameon=False, ncol=3, loc='upper left')
    ticks = t[::max(1, len(t) // 6)]
    top.set_xticks(ticks, [str(dates[i]) for i in ticks], fontsize=7, color=muted)

    centre = (table['first'].map(dict(zip(dates, t))).to_numpy() + table['last'].map(dict(zip(dates, t))).to_numpy()) / 2
    for flips, colour in [(False, blue), (True, orange)]:
        rows = table.flips.to_numpy() == flips
        if rows.any():
            bottom.errorbar(centre[rows], 1e3 * table.estimate[rows],
                            yerr=1e3 * np.vstack([table.estimate[rows] - table.low[rows],
                                                  table.high[rows] - table.estimate[rows]]),
                            fmt='o', ms=4, color=colour, mfc=colour if flips else 'white', lw=1.2, capsize=0,
                            label='decision changes' if flips else 'decision unchanged')
    bottom.axhline(1e3 * y.mean(), color=ink, lw=1, ls='--')
    bottom.axhline(0, color=muted, lw=0.8)
    bottom.set_ylabel('estimate without block', fontsize=8, color=ink)
    bottom.set_xticks(ticks, [str(dates[i]) for i in ticks], fontsize=7, color=muted)
    bottom.legend(fontsize=7, frameon=False, loc='upper left', ncol=2)
    for ax in (top, bottom):
        ax.set_xlim(-1, len(y))
        ax.tick_params(axis='y', labelsize=7, colors=muted)
        ax.grid(axis='y', color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(grid)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def pipeline_series(source, panel_params=None, seed=0):
    """(yyyymm, Y_t) from data/results/y_series_<source>.csv, or, given synthetic PanelParams, from a fresh
    synthetic panel run through the pipeline with the Part 0 settings."""
    if panel_params is None:
        path = ROOT / 'data' / 'results' / f'y_series_{source}.csv'
        if not path.exists():
            raise SystemExit(f'{path} is missing: run pipeline.py first')
        out = pd.read_csv(path)
    else:
        from config import Settings
        from pipeline import by_month, run
        from synthetic import simulate_panel
        panel, baseline, additional = simulate_panel(panel_params, seed)
        out = run(by_month(panel, baseline, additional), Settings())
    return out.yyyymm.to_numpy(), out.y.to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--synthetic', action='store_true', help='use data/synthetic instead of data/monthly')
    parser.add_argument('--tail-df', type=float, default=None, help='simulate a Student-t synthetic panel first')
    parser.add_argument('--signal-scale', type=float, default=None,
                        help='simulate a synthetic panel with this strength of Z first (default panel: 1)')
    parser.add_argument('--block', type=int, default=12, help='dates per deleted block')
    args = parser.parse_args()

    panel_params, name = None, 'synthetic' if args.synthetic else 'monthly'
    if args.tail_df is not None or args.signal_scale is not None:
        from synthetic import PanelParams
        knobs = {'tail_df': args.tail_df, 'signal_scale': args.signal_scale}
        knobs = {key: value for key, value in knobs.items() if value is not None}
        panel_params = PanelParams(**knobs)
        name = 'synthetic' + ''.join(f'_{key}{value:g}' for key, value in knobs.items())
    dates, y = pipeline_series(name, panel_params)
    table = pd.concat([block_deletion(y, args.block, method, dates=dates).assign(method=method)
                       for method in METHODS], ignore_index=True)
    out = ROOT / 'data' / 'results' / f'sensitivity_{name}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    plot(y, dates, table[table.method == 'ewc'], ROOT / 'report' / 'figures' / f'sensitivity_{name}.pdf',
         args.block)

    for key, value in summary(y, args.block).items():
        print(f'{key:38s} {value:.5f}' if isinstance(value, float) else f'{key:38s} {value}')
    print('\nMost extreme dates:')
    print(extreme_dates(y, dates).round(5).to_string(index=False))
    print(f'\nSaved {out.relative_to(ROOT)} and report/figures/sensitivity_{name}.pdf')


if __name__ == '__main__':
    main()
