"""Figures and tables of the final run on real data, for the report.

Run: pixi run python scripts/real_figures.py [--only NAME ...]
     -> report/figures/final/real_<name>.pdf and report/tables/real_<name>.tex

Everything is read from report/results/final/ (the committed outputs of the single run of
final_run.py --real, 2 December 2026), so the figures can be redrawn without the licensed data. Nothing
is re-estimated: every bound, estimate and diagnostic is the one the final run wrote. Values of Y_t are
shown in basis points of log utility per month (1 bp = 0.0001, about one basis point of net return).
The style (colours, markers, fonts, width) is that of report_figures.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from report_figures import (
    AXIS,
    BAND,
    INK,
    INK_2,
    MUTED,
    STYLE,
    WIDTH,
    _axes,
    _legend,
    _pyplot,
    _save,
)

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / 'report' / 'results' / 'final'
SPLITS = ROOT / 'report' / 'results' / 'feature_splits'   # exploratory splits, after the final run
TABLES = ROOT / 'report' / 'tables'
BP = 1e4                       # Y_t in basis points per month
# Y_t-only bounds of intervals.csv, mapped to the style keys, in the order of the figure.
BOUNDS = {'EWC': 'ewc', 'self-normalised': 'sn', 'HAC (Andrews)': 'andrews', 'block bootstrap': 'boot',
          'naive': 'naive'}
# Part 4 bounds of outside.csv (network predictor), mapped to style keys.
OUTSIDE = {'PPI++ (self-normalised), f = mlp imputation': 'ppi_sn', 'PPI++ (HAC), f = mlp imputation': 'ppi'}
LABELS = {'ewc': 'EWC, $\\nu = 8$ (main rule)', 'sn': 'Self-normalised', 'andrews': 'HAC, Andrews $k$',
          'boot': 'Block bootstrap', 'naive': 'Naive', 'ppi_sn': 'Self-normalised PPI++\n(secondary, Part 4)',
          'ppi': 'PPI++, HAC variance\n(reference, Part 4)'}
# Two series that are not interval methods: neutral ink for B alone, the first categorical hue for B + Z.
BOOK_B, BOOK_BZ = INK_2, STYLE['ewc'][1]


def load(final=FINAL):
    """Every output of the final run that the figures use, as a dict of tables (and run.json)."""
    tables = {name: pd.read_csv(final / f'{name}.csv') for name in
              ('y_series', 'intervals', 'outside', 'states', 'preview_lengths', 'overlap')}
    for name in ('dependence', 'power', 'sensitivity_summary'):
        values = pd.read_csv(final / f'{name}.csv', index_col=0)['value']
        numeric = pd.to_numeric(values, errors='coerce')                # text readings stay as text
        tables[name] = numeric.astype(object).where(numeric.notna(), values)
    tables['run'] = json.loads((final / 'run.json').read_text())
    tables['splits'] = pd.read_csv(SPLITS / 'splits.csv')
    return tables


def months(yyyymm):
    """Formation months yyyymm as decimal years at mid-month (200501 -> 2005.04)."""
    yyyymm = np.asarray(yyyymm)
    return yyyymm // 100 + (yyyymm % 100 - 0.5) / 12


def halves_split(yyyymm):
    """Decimal year where the later half of the preview starts (as states.halves: first n // 2 dates)."""
    yyyymm = np.sort(np.asarray(yyyymm))
    return float(months(yyyymm[len(yyyymm) // 2]) - 0.5 / 12)


# ------------------------------------------------------------------------------------------- figures

def series(data):
    """Top: cumulative log wealth of the two books. Middle: Y_t and its 12-month mean, with the mean of each
    half. Bottom: cumulative sum of Y_t."""
    plt = _pyplot()
    y = data['y_series']
    x = months(y.yyyymm)
    split = halves_split(y.yyyymm)
    fig, (top, mid, bottom) = plt.subplots(3, 1, figsize=(WIDTH, 5.4), sharex=True,
                                           gridspec_kw={'height_ratios': [1, 1.15, 0.9]})
    for ax in (top, mid, bottom):
        _axes(ax)
        ax.axvline(split, color=AXIS, lw=0.7, ls=(0, (3, 2)), zorder=1)
    top.plot(x, np.cumsum(np.log1p(y.q0)), color=BOOK_B, lw=1.3, label='baseline features $B$ only')
    top.plot(x, np.cumsum(np.log1p(y.q1)), color=BOOK_BZ, lw=1.3, label='$B$ and $Z$')
    top.axhline(0, color=MUTED, lw=0.6)
    top.set_ylabel('cumulative log\nnet return')
    top.legend(loc='lower left', ncol=2, handlelength=1.6)
    top.set_title('The two long-short books, net of costs', loc='left')

    mid.bar(x, BP * y.y, width=1 / 12, color=AXIS, lw=0, label='$Y_t$')
    rolling = (BP * y.y).rolling(12).mean()
    mid.plot(x, rolling, color=BOOK_BZ, lw=1.4, label='12-month mean')
    mid.axhline(0, color=MUTED, lw=0.6)
    first = x < split
    for part, colour in ((first, INK), (~first, INK)):
        mid.plot([x[part].min(), x[part].max()], [BP * y.y[part].mean()] * 2, color=colour, lw=1.0,
                 ls=(0, (1, 1)))
    mid.annotate(f'mean {BP * y.y[first].mean():+.1f}', (x[first].min(), BP * y.y[first].mean()),
                 xytext=(0, 4), textcoords='offset points', fontsize=6.5, color=INK)
    mid.annotate(f'mean {BP * y.y[~first].mean():+.1f}', (x[~first].min(), BP * y.y[~first].mean()),
                 xytext=(0, -9), textcoords='offset points', fontsize=6.5, color=INK)
    limit = np.nanpercentile(np.abs(BP * y.y), 99) * 1.1
    mid.set_ylim(-limit, limit)
    mid.set_ylabel('$Y_t$ (bp per month)')
    mid.legend(loc='upper right', ncol=2, handlelength=1.6)
    mid.set_title('Monthly gain from adding $Z$, $Y_t$ (dotted: mean of each half of the preview)',
                  loc='left')

    bottom.plot(x, np.cumsum(BP * y.y), color=BOOK_BZ, lw=1.4)
    bottom.axhline(0, color=MUTED, lw=0.6)
    bottom.set_ylabel('cumulative $Y_t$ (bp)')
    bottom.set_title('Cumulative gain from adding $Z$', loc='left')
    bottom.set_xlim(x.min() - 0.1, x.max() + 0.1)
    bottom.annotate('later half of the preview', (split, 0), xycoords=('data', 'axes fraction'), xytext=(3, 3),
                    textcoords='offset points', fontsize=6.5, color=MUTED, va='bottom')
    fig.tight_layout(h_pad=0.6)
    _save(fig, 'real_series')


def bounds(data):
    """Every one-sided 90% lower bound of the final run: the Y_t-only intervals and the Part 4 ones, each
    with its estimate, against 0 (the rule) and the smallest gain detected 80% of the time."""
    plt = _pyplot()
    rows = [(key, r.estimate, r.low) for r in data['intervals'].itertuples() for name, key in BOUNDS.items()
            if r.method == name]
    rows += [(key, r.estimate, r.low) for r in data['outside'].itertuples() for name, key in OUTSIDE.items()
             if r.method == name]
    mde = BP * data['power']['mde80']
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    _axes(ax, grid='x')
    positions = np.arange(len(rows))[::-1].astype(float)
    positions[-len(OUTSIDE):] -= 0.5                               # a gap before the Part 4 rows
    right = max(mde, max(BP * e for _, e, _ in rows)) + 4
    for pos, (key, estimate, low) in zip(positions, rows):
        _, colour, marker = STYLE[key]
        ax.annotate('', xy=(right, pos), xytext=(BP * low, pos),
                    arrowprops={'arrowstyle': '-|>', 'color': colour, 'lw': 1.2, 'shrinkA': 0, 'shrinkB': 0,
                                'mutation_scale': 7})
        ax.plot(BP * low, pos, '|', color=colour, ms=9, mew=1.6)
        ax.plot(BP * estimate, pos, marker, color=colour, ms=5, mec='white', mew=0.5, zorder=3)
        ax.annotate(f'{BP * low:.1f}', (BP * low, pos), xytext=(0, 6), textcoords='offset points',
                    ha='center', fontsize=6.5, color=INK_2)
    ax.axvline(0, color=INK, lw=0.8)
    ax.axvline(mde, color=MUTED, lw=0.8, ls=(0, (3, 2)))
    gap = (positions[-len(OUTSIDE) - 1] + positions[-len(OUTSIDE)]) / 2     # between the two groups of rows
    ax.annotate('smallest gain detected 80% of the time', (mde, gap), xytext=(-3, 0),
                textcoords='offset points', fontsize=6.5, color=MUTED, va='center', ha='right')
    ax.set_yticks(positions, [LABELS[key] for key, _, _ in rows])
    ax.set_ylim(positions[-1] - 0.7, positions[0] + 0.7)
    ax.set_xlim(None, right + 0.5)
    ax.set_xlabel('bp of log utility per month   (dot: estimate; bar and arrow: one-sided 90% bound $[\\,\\cdot\\,, +\\infty)$)')
    ax.tick_params(axis='y', length=0)
    ax.set_title('One-sided 90% lower bounds for $\\theta^* = E[Y_t]$: every bound is below 0, so $Z$ is not bought',
                 loc='left')
    fig.tight_layout()
    _save(fig, 'real_bounds')


def previews(data):
    """Point 21-22: the bounds for previews ending in December 2019 and their power."""
    plt = _pyplot()
    table = data['preview_lengths']
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    _axes(ax)
    x = np.arange(len(table))
    unreliable = ~table.reliable.astype(bool).to_numpy()
    for i in np.flatnonzero(unreliable):
        ax.axvspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
    ax.plot(x, BP * table.mde80, color=MUTED, lw=1.0, ls=(0, (3, 2)), marker='_', ms=8,
            label='smallest gain detected 80% of the time')
    for key, column, offset in (('ewc', 'ewc_low', -0.08), ('sn', 'self_norm_low', 0.08)):
        _, colour, marker = STYLE[key]
        ax.plot(x + offset, BP * table[column], marker, color=colour, ms=5, mec='white', mew=0.5, ls='none',
                label=f'{STYLE[key][0]}: lower bound')
    ax.plot(x, BP * table.mean_y, 'o', color=INK, ms=3.5, ls='none', label='estimate $\\bar Y$')
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [f'{m} months\n({p:g}-year preview)' for m, p in zip(table.measured_months,
                                                                          table.preview_years)])
    ax.set_xlim(-0.5, len(table) - 0.5)
    ax.set_ylabel('bp per month')
    ax.annotate('too short to be reliable (point 21)', (-0.45, 0), xycoords=('data', 'axes fraction'),
                xytext=(0, 3), textcoords='offset points', ha='left', va='bottom', fontsize=6.5, color=MUTED)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.6, fontsize=7,
              columnspacing=1.2, borderaxespad=0.3)
    fig.tight_layout()
    _save(fig, 'real_previews')


def states(data):
    """Market states and halves: estimates with their two-sided 80% intervals, self-normalised and HAC."""
    plt = _pyplot()
    table = data['states']
    groups = [('volatility', ['low', 'high', 'high - low'], ['calm months', 'volatile months', 'volatile $-$ calm'],
               'Calm and volatile months'),
              ('halves', ['earlier', 'later', 'later - earlier'], ['2005–2012', '2012–2019', 'later $-$ earlier'],
               'Earlier and later halves of the preview')]
    methods = [('self_norm', 'sn', -0.1), ('hac', 'andrews', 0.1)]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharey=True)
    for ax, (split, order, labels, title) in zip(axes, groups):
        _axes(ax)
        ax.axhline(0, color=INK, lw=0.8)
        ax.axvspan(1.5, 2.5, color=BAND, lw=0, zorder=0)
        for method, key, offset in methods:
            cells = table[(table.split == split) & (table.method == method)].set_index('state').reindex(order)
            _, colour, marker = STYLE[key]
            x = np.arange(len(order)) + offset
            ax.errorbar(x, BP * cells.estimate, yerr=[BP * (cells.estimate - cells.low), BP * (cells.high - cells.estimate)],
                        fmt=marker, color=colour, ecolor=colour, ms=5, elinewidth=1.2, capsize=0, mec='white', mew=0.5)
        counts = table[(table.split == split) & (table.method == 'self_norm')].set_index('state').n_obs.reindex(order)
        ax.set_xticks(range(len(order)), [f'{label}\n({n:.0f} months)' if i < 2 else label
                                         for i, (label, n) in enumerate(zip(labels, counts))])
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_title(title, loc='left')
    axes[0].set_ylabel('bp per month')
    _legend(fig, ['sn', 'andrews'], ncol=2, y=1.0, lines=False)
    fig.tight_layout()
    _save(fig, 'real_states')


def overlap(data):
    """Point 20: how well the baseline features predict each additional feature."""
    plt = _pyplot()
    table = data['overlap'].sort_values('multiple_corr')
    threshold = 0.8
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    _axes(ax, grid='x')
    y = np.arange(len(table))
    ax.barh(y, table.multiple_corr, color=STYLE['ewc'][1], height=0.7, lw=0)
    median = table.multiple_corr.median()
    ax.axvline(median, color=INK, lw=0.8)
    ax.axvline(threshold, color=MUTED, lw=0.8, ls=(0, (3, 2)))
    ax.annotate(f'median {median:.2f}', (median, 0), xytext=(3, 0), textcoords='offset points',
                fontsize=6.5, color=INK, va='bottom')
    ax.annotate(f'{threshold:g}: $Z$ largely\nduplicates $B$', (threshold, 0), xytext=(-3, 0),
                textcoords='offset points', fontsize=6.5, color=MUTED, ha='right', va='bottom')
    ax.set_yticks(y, table.feature, fontsize=6.5)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(table) - 0.4)
    ax.set_xlabel('multiple correlation with the 42 baseline features (preview, features only)')
    ax.set_title('Overlap of each additional feature with the baseline features (point 20)', loc='left')
    fig.tight_layout()
    _save(fig, 'real_overlap')


# -------------------------------------------------------------------------------------------- tables

def _write(name, lines):
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f'real_{name}.tex'
    path.write_text('\n'.join(lines) + '\n')
    print(f'Saved report/tables/{path.name}')


def _bp(value):
    return f'{BP * value:+.1f}'.replace('-', '$-$')


def table_bounds(data):
    """Estimates and one-sided 90% lower bounds of every method, in bp per month."""
    lines = ['\\begin{tabular}{@{}llrrl@{}}', '\\toprule',
             'method & role & estimate & lower bound & bound above 0? \\\\', '\\midrule']
    for r in data['intervals'].itertuples():
        lines.append(f'{r.method} & {r.role} & {_bp(r.estimate)} & {_bp(r.low)} & '
                     f'{"yes" if r.low > 0 else "no"} \\\\')
    lines.append('\\midrule')
    for r in data['outside'].itertuples():
        method = r.method.replace('f = mlp imputation', 'network $f$').replace('f = linear imputation', 'linear $f$')
        lines.append(f'{method} & {r.role} & {_bp(r.estimate)} & {_bp(r.low)} & '
                     f'{"yes" if r.low > 0 else "no"} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    _write('bounds', lines)


def table_diagnostics(data):
    """The readings of points 19-22, the two books and the ridge penalties."""
    y, dep, power, run = data['y_series'], data['dependence'], data['power'], data['run']
    alphas = max(run['settings']['alphas'])
    overlap = data['overlap'].multiple_corr
    rows = [
        ('Measured months $n$', f'{len(y)}'),
        ('Mean of $Y_t$, sd of $Y_t$ (bp per month)', f'{_bp(y.y.mean())}, {BP * y.y.std(ddof=1):.1f}'),
        ('Months with $Y_t > 0$', f'{100 * (y.y > 0).mean():.0f}\\%'),
        ('Mean net return, $B$ only / $B$ and $Z$ (\\% per month)', f'{100 * y.q0.mean():.2f} / {100 * y.q1.mean():.2f}'.replace('-', '$-$')),
        ('Mean turnover, $B$ only / $B$ and $Z$', f'{y.turnover0.mean():.2f} / {y.turnover1.mean():.2f}'),
        ('Months at the largest ridge penalty, $B$ only / $B$ and $Z$',
         f'{100 * (y.alpha0 == alphas).mean():.0f}\\% / {100 * (y.alpha1 == alphas).mean():.0f}\\%'),
        ('Point 19: $\\hat\\Omega_{\\text{EWC}}/\\hat\\gamma_0$ (HAC Andrews)',
         f'{dep["ratio_ewc"]:.2f} ({dep["ratio_hac_andrews"]:.2f}), {dep["regime"]}'),
        ('Autocorrelation of $Y_t$ at lag 1', f'{dep["acf_1"]:+.2f}'.replace('-', '$-$')),
        ('Point 20: multiple correlation of $Z$ with $B$, median (max)', f'{overlap.median():.2f} ({overlap.max():.2f})'),
        ('Point 22: gain detected 80\\% of the time (bp; sd of $Y_t$)',
         f'{BP * power["mde80"]:.1f}; {power["mde80_sd"]:.2f}'),
        ('Months needed for 80\\% power at 0.1 / 0.2 / 0.3 sd',
         ' / '.join(f'{power[f"months for {s} sd"]:.0f}' for s in ('0.1', '0.2', '0.3'))),
    ]
    lines = ['\\begin{tabular}{@{}lr@{}}', '\\toprule', 'quantity & value \\\\', '\\midrule']
    lines += [f'{name} & {value} \\\\' for name, value in rows]
    lines += ['\\bottomrule', '\\end{tabular}']
    _write('diagnostics', lines)


def table_previews(data):
    """Point 21: previews ending in December 2019."""
    lines = ['\\begin{tabular}{@{}rrrrrrl@{}}', '\\toprule',
             'months & years & mean & EWC bound & SN bound & detects (bp) & reliable \\\\', '\\midrule']
    for r in data['preview_lengths'].itertuples():
        lines.append(f'{r.measured_months} & {r.preview_years:g} & {_bp(r.mean_y)} & {_bp(r.ewc_low)} & '
                     f'{_bp(r.self_norm_low)} & {BP * r.mde80:.1f} & {"yes" if r.reliable else "no"} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    _write('previews', lines)


# Labels of the exploratory splits (rows of the splits figure and table), the official run first.
SPLIT_LABELS = {'final': ('Price', 'Analyst + Event'), 'analyst': ('Price', 'Analyst'), 'event': ('Price', 'Event'),
                'small_b': ('8 classic signals', 'Analyst'), 'small_b_all': ('8 classic signals', 'Analyst + Event')}


def split_rows(data):
    """The official run and the four exploratory splits: one row each, with the same columns."""
    y, bounds = data['y_series'], data['intervals'].set_index('method').low
    official = {'split': 'final', 'n_baseline': len(data['run']['baseline']),
                'n_additional': len(data['run']['additional']), 'mean_y': y.y.mean(), 'ewc_low': bounds['EWC'],
                'self_norm_low': bounds['self-normalised'], 'ewc_low_bonferroni': np.nan, 'p_value': np.nan,
                'holm_value': np.nan, 'part4_low': data['outside'].set_index('role').low['secondary'],
                'q0': y.q0.mean(), 'q1': y.q1.mean()}
    return pd.concat([pd.DataFrame([official]), data['splits']], ignore_index=True)


def splits(data):
    """Exploratory splits: estimate, one-sided 90% EWC bound and the Bonferroni bound, next to the final run."""
    plt = _pyplot()
    rows = split_rows(data)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    _axes(ax, grid='x')
    positions = np.arange(len(rows))[::-1].astype(float)
    positions[1:] -= 0.5                                            # a gap after the official run
    right = max(4.0, BP * rows.mean_y.max() + 4)
    colour, marker = STYLE['ewc'][1], STYLE['ewc'][2]
    for pos, r in zip(positions, rows.itertuples()):
        ax.annotate('', xy=(right, pos), xytext=(BP * r.ewc_low, pos),
                    arrowprops={'arrowstyle': '-|>', 'color': colour, 'lw': 1.2, 'shrinkA': 0, 'shrinkB': 0,
                                'mutation_scale': 7})
        ax.plot(BP * r.ewc_low, pos, '|', color=colour, ms=9, mew=1.6)
        if np.isfinite(r.ewc_low_bonferroni):
            ax.plot(BP * r.ewc_low_bonferroni, pos, '|', color=MUTED, ms=7, mew=1.2)
        ax.plot(BP * r.mean_y, pos, marker, color=colour if r.split != 'final' else INK, ms=5, mec='white',
                mew=0.5, zorder=3)
        ax.annotate(f'{BP * r.ewc_low:.1f}', (BP * r.ewc_low, pos), xytext=(-3, 5), textcoords='offset points',
                    ha='right', fontsize=6.5, color=INK_2)
    labels = []
    for r in rows.itertuples():
        b, z = SPLIT_LABELS[r.split]
        head = 'Final run (pre-registered)' if r.split == 'final' else f'Split {r.split.replace("_", " ")}'
        labels.append(f'{head}\nB: {b} ({r.n_baseline}), Z: {z} ({r.n_additional})')
    ax.set_yticks(positions, labels, fontsize=6.5)
    ax.tick_params(axis='y', length=0)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_ylim(positions[-1] - 0.6, positions[0] + 0.7)
    ax.set_xlim(None, right + 0.5)
    ax.set_xlabel('bp per month   (dot: estimate; blue bar and arrow: one-sided 90% EWC bound; grey bar: '
                  'Bonferroni 97.5%)')
    ax.set_title('Other feature splits (exploratory): no one-sided 90% bound is above 0', loc='left')
    fig.tight_layout()
    _save(fig, 'real_splits')


def table_splits(data):
    """The official run and the four exploratory splits, in bp per month."""
    lines = ['\\begin{tabular}{@{}lllrrrrrl@{}}', '\\toprule',
             'split & $B$ & $Z$ & mean & EWC 90\\% & SN 90\\% & EWC 97.5\\% & $p$ & Holm \\\\', '\\midrule']
    for r in split_rows(data).itertuples():
        b, z = SPLIT_LABELS[r.split]
        name = 'final run' if r.split == 'final' else r.split.replace('_', '\\_')
        extra = ('--- & --- & ---' if r.split == 'final' else
                 f'{_bp(r.ewc_low_bonferroni)} & {r.p_value:.2f} & {"value" if r.holm_value else "no"}')
        lines.append(f'{name} & {b} ({r.n_baseline}) & {z} ({r.n_additional}) & {_bp(r.mean_y)} & '
                     f'{_bp(r.ewc_low)} & {_bp(r.self_norm_low)} & {extra} \\\\')
        if r.split == 'final':
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}']
    _write('splits', lines)


FIGURES = {'series': series, 'bounds': bounds, 'previews': previews, 'states': states, 'overlap': overlap,
           'table_bounds': table_bounds, 'table_diagnostics': table_diagnostics, 'table_previews': table_previews,
           'splits': splits, 'table_splits': table_splits}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--only', nargs='+', choices=sorted(FIGURES), help='draw only these')
    args = parser.parse_args()
    data = load()
    for name in args.only or FIGURES:
        FIGURES[name](data)


if __name__ == '__main__':
    main()
