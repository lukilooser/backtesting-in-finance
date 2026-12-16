"""Figures of the simulation studies, drawn from their saved results (no real data).

Run: pixi run python scripts/report_figures.py [--only NAME ...]
     -> report/figures/final/<name>.pdf (and report/figures/report/ for the report's copies)

Reads data/results/ written by coverage.py, coverage_var.py, coverage_level2.py, coverage_outside.py,
level2_outside.py, level2_impute.py and level2_impute_realistic.py, so run those first. Every method keeps
the same colour and marker in all figures. Coverage is the share of one-sided 90% lower bounds at most the
truth (target 90%); the margin is the estimate minus the bound, divided by the margin of the bound that
knows the true variance.

The code calls the three simulation levels Level 1, Level 1.5 and Level 2; the report calls them Level 1,
2 and 3. dependence_ladder_report draws the same figure with the report's names.

  level1_by_n        coverage and margin against the measured months n, three dependence designs
  dependence_ladder  every scenario at n = 180, ordered by the dependence of Y_t
  dependence_ladder_report  the same, with the report's level names (report/figures/report/)
  tradeoff           coverage against margin in the most persistent scenario of each level
  part4_level1       outside data on simulated series, without and with a persistent X_t
  part4_level2       outside data on simulated stock panels (summaries and network imputation)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from inference import ewc_ci

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
OUT = ROOT / 'report' / 'figures' / 'final'
# The report calls the levels 1, 2 and 3 where the code says 1, 1.5 and 2; the copies of the figures with
# the report's names go to OUT_REPORT.
OUT_REPORT = ROOT / 'report' / 'figures' / 'report'
LEVEL_TAGS = {'code': {'Level 1': 'L1', 'Level 1.5': 'L1.5', 'Level 2': 'L2'},
              'report': {'Level 1': 'L1', 'Level 1.5': 'L2', 'Level 2': 'L3'}}
N = 180                # measured months of the preview
LEVEL = 100 * Settings().confidence   # one-sided 90% lower bound (%)
WIDTH = 6.3            # text width of the report in inches (A4, 2.5 cm margins)

# Ink and chrome (light surface, print).
SURFACE, INK, INK_2, MUTED, GRID, AXIS = '#ffffff', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BAND = '#f0efec'
# One entry per method: label, colour and marker, fixed across every figure. Colours are the validated
# categorical slots in their fixed order (node validate_palette.js: all checks pass in light mode; three
# slots are below 3:1 on white, so every series also has its own marker and a legend).
STYLE = {
    'ewc':        ('EWC, $\\nu = 8$ (main)', '#2a78d6', 'o'),
    'sn':         ('Self-normalised', '#eb6834', 's'),
    'hac':        ('HAC, rule $k$', '#1baf7a', 'D'),
    'andrews':    ('HAC, Andrews $k$', '#eda100', '^'),
    'boot':       ('Block bootstrap', '#e87ba4', 'v'),
    'ppi':        ('PPI++', '#008300', 'P'),
    'ppi_sn':     ('Self-normalised PPI++', '#6250d6', 'X'),
    'ppi_oracle': ('PPI++, true variance', '#e34948', 'h'),
    # A ninth method takes no new hue: the EWC hue two steps darker (its family), with its own marker.
    'ppi_ewc':    ('EWC PPI++', '#184f95', 'p'),
    'naive':      ('Naive', '#a8a7a0', 'o'),
    'oracle':     ('True variance (benchmark)', INK, '*'),
}
# Method names of each study, mapped to the keys above.
NAMES_L1 = {'naive': 'naive', 'hac_rule': 'hac', 'hac_andrews': 'andrews', 'boot_rule': 'boot',
            'self_norm': 'sn', 'ewc_df8': 'ewc', 'oracle': 'oracle'}
Y_ONLY = ['naive', 'hac', 'andrews', 'boot', 'sn', 'ewc']
# Legend of the Y_t-only figures, filled column by column: first row EWC, self-normalised, bootstrap and
# the benchmark; second row the two HAC and the naive interval.
LEGEND_Y_ONLY = ['ewc', 'hac', 'sn', 'andrews', 'boot', 'naive', 'oracle']


def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7,
        'ytick.labelsize': 7, 'legend.fontsize': 7.5, 'mathtext.fontset': 'dejavusans',
        'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': AXIS, 'axes.linewidth': 0.6,
        'axes.facecolor': SURFACE, 'figure.facecolor': SURFACE, 'axes.titlecolor': INK,
        'xtick.color': AXIS, 'ytick.color': AXIS, 'xtick.labelcolor': INK_2, 'ytick.labelcolor': INK_2,
        'xtick.major.size': 2.5, 'ytick.major.size': 0, 'xtick.major.width': 0.6,
        'grid.color': GRID, 'grid.linewidth': 0.5, 'lines.linewidth': 1.4, 'lines.markersize': 4.5,
        'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
    })
    return plt


def _axes(ax, grid='y'):
    ax.grid(axis=grid)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def _target(ax, level=LEVEL, half_band=None, label=True):
    """The nominal level as a hairline, with an optional band of +/- half_band points (Monte Carlo noise)."""
    if half_band:
        ax.axhspan(level - half_band, level + half_band, color=BAND, lw=0, zorder=0)
    ax.axhline(level, color=MUTED, lw=0.7, zorder=1)
    if label:
        ax.annotate(f'{level:g}%', (1, level), xycoords=('axes fraction', 'data'), xytext=(2, 0),
                    textcoords='offset points', va='center', ha='left', fontsize=6.5, color=MUTED)


def _legend(fig, keys, ncol, y=1.0, lines=True):
    """Legend above the panels; keys fill it column by column. `lines` False shows markers only."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=STYLE[k][1], marker=STYLE[k][2], lw=(1.4 if k != 'oracle' else 0.9) * lines,
                      markersize=5 if STYLE[k][2] != '*' else 7, label=STYLE[k][0]) for k in keys]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, y), ncol=ncol, handlelength=1.8,
               columnspacing=1.4, borderaxespad=0)


def _save(fig, name, out=None):
    out = OUT if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{name}.pdf'
    fig.savefig(path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f'Saved {path.relative_to(ROOT)}')


def relative_width(table, keys=('design',)):
    """Mean margin divided by the oracle margin of the same cell."""
    keys = list(keys)
    oracle = table[table.method == 'oracle'].set_index(keys).margin
    index = pd.MultiIndex.from_frame(table[keys]) if len(keys) > 1 else table[keys[0]]
    return table.margin.to_numpy() / oracle.reindex(index).to_numpy()


# ---------------------------------------------------------------------------------------------- Level 1

L1_DESIGNS = [('iid', 'i.i.d.'), ('full', 'AR(1) 0.3, volatility regimes, $t_5$'),
              ('strong_ar', 'AR(1) 0.6, volatility regimes, $t_5$')]


def level1_by_n():
    """Coverage and margin against the measured months n, for three dependence designs."""
    plt = _pyplot()
    table = pd.read_csv(RESULTS / 'coverage_level1.csv')
    table = table[table.method.isin(NAMES_L1)].assign(key=lambda d: d.method.map(NAMES_L1))
    table['margin_rel'] = relative_width(table, ('design', 'n'))
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.9), sharex=True, sharey='row')
    for col, (design, title) in enumerate(L1_DESIGNS):
        cell = table[table.design == design]
        top, bottom = axes[0, col], axes[1, col]
        half = 1.96 * 100 * np.sqrt(LEVEL / 100 * (1 - LEVEL / 100) / _reps(cell))
        _target(top, half_band=half, label=col == 2)
        bottom.axhline(1, color=MUTED, lw=0.7, zorder=1)
        for key in Y_ONLY + ['oracle']:
            line = cell[cell.key == key].sort_values('n')
            _, colour, marker = STYLE[key]
            kw = {'color': colour, 'marker': marker, 'zorder': 3 if key == 'ewc' else 2,
                  'lw': 1.8 if key == 'ewc' else 1.2, 'markersize': 6 if marker == '*' else 4.2}
            if key == 'oracle':
                kw.update(lw=0.9)
            top.plot(line.n, 100 * line.coverage, **kw)
            if key != 'oracle':
                bottom.plot(line.n, line.margin_rel, **kw)
        top.set_title(title, loc='left')
        for ax in (top, bottom):
            _axes(ax)
        bottom.set_xticks(sorted(cell.n.unique()))
        bottom.set_xlabel('measured months $n$')
    axes[0, 0].set_ylabel('coverage (%)')
    axes[1, 0].set_ylabel('margin / true-variance margin')
    _legend(fig, LEGEND_Y_ONLY, ncol=4, y=1.0)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    _save(fig, 'level1_by_n')


def _reps(cell):
    """Replications behind a coverage cell, recovered from its Monte Carlo se."""
    row = cell[(cell.coverage > 0) & (cell.coverage < 1)].iloc[0]
    return row.coverage * (1 - row.coverage) / row.mc_se ** 2


# ------------------------------------------------------------------------------------ dependence ladder

def scenarios():
    """One row per scenario and method at n = 180, from Levels 1, 1.5 and 2, with the dependence ratio
    Omega / gamma_0 of the scenario and the margin relative to the true-variance bound."""
    from coverage import DESIGNS as L1
    rows = []
    level1 = pd.read_csv(RESULTS / 'coverage_level1.csv')
    for design, label in [('iid', 'i.i.d.'), ('full', 'AR 0.3\n+ regimes'), ('strong_ar', 'AR 0.6\n+ regimes')]:
        phi = L1[design].phi
        rows.append(level1[(level1.design == design) & (level1.n == N)].assign(
            level='Level 1', scenario=label, ratio=(1 + phi) / (1 - phi)))
    level15 = pd.read_csv(RESULTS / 'coverage_level1_5.csv')
    ratios = pd.read_csv(RESULTS / 'coverage_level1_5_designs.csv').set_index('design').omega_ratio
    labels15 = {'realistic': 'VAR\nfeatures', 'persistent': 'persistent\nfeatures',
                'strong': 'strong\nsignal', 'strong_persistent': 'strong,\npersistent'}
    for design, label in labels15.items():
        rows.append(level15[level15.design == design].assign(level='Level 1.5', scenario=label,
                                                             ratio=ratios[design]))
    level2 = pd.read_csv(RESULTS / 'coverage_level2.csv')
    labels2 = {'iid_market': 'i.i.d.\nfeatures', 'iid': 'default\npanel', 'signal_1': 'persistent\npayoff, s = 1',
               'signal_2': 'persistent\npayoff, s = 2'}
    for design, label in labels2.items():
        cell = level2[level2.design == design]
        rows.append(cell.assign(level='Level 2', scenario=label, ratio=cell.omega_ratio.iloc[0]))
    table = pd.concat(rows, ignore_index=True)
    table = table[table.method.isin(NAMES_L1)].assign(key=lambda d: d.method.map(NAMES_L1))
    table['margin_rel'] = relative_width(table, ('level', 'scenario'))
    return table


def dependence_ladder(naming='code'):
    """`naming='report'` tags the levels as the final report does and saves to OUT_REPORT."""
    plt = _pyplot()
    table = scenarios()
    order = (table.drop_duplicates(['level', 'scenario']).sort_values('ratio', kind='stable')
             [['level', 'scenario', 'ratio']].reset_index(drop=True))
    keys = Y_ONLY
    offsets = dict(zip(keys, np.linspace(-0.3, 0.3, len(keys))))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(WIDTH, 4.4), sharex=True,
                                      gridspec_kw={'height_ratios': [1.25, 1]})
    _target(top, half_band=None)
    bottom.axhline(1, color=MUTED, lw=0.7, zorder=1)
    for i in range(len(order)):
        if i % 2:
            for ax in (top, bottom):
                ax.axvspan(i - 0.5, i + 0.5, color='#f7f7f5', lw=0, zorder=0)
    for key in keys:
        _, colour, marker = STYLE[key]
        cell = order.merge(table[table.key == key], on=['level', 'scenario'], how='left')
        x = np.arange(len(order)) + offsets[key]
        size = 5 if key == 'ewc' else 4
        top.errorbar(x, 100 * cell.coverage, yerr=196 * cell.mc_se, fmt=marker, color=colour, ms=size,
                     elinewidth=0.6, capsize=0, zorder=3 if key == 'ewc' else 2,
                     mec='white', mew=0.4)
        bottom.plot(x, cell.margin_rel, marker, color=colour, ms=size, mec='white', mew=0.4,
                    zorder=3 if key == 'ewc' else 2)
    for ax in (top, bottom):
        _axes(ax)
    top.set_ylabel('coverage (%)')
    top.set_ylim(top=100)
    bottom.set_ylabel('margin / true-variance margin')
    ticks = [f'{s}\n\n{r:.1f}' if '\n' in s else f'{s}\n\n\n{r:.1f}' for s, r in zip(order.scenario, order.ratio)]
    bottom.set_xticks(range(len(order)), ticks, fontsize=6.3, linespacing=1.15)
    bottom.set_xlim(-0.6, len(order) - 0.4)
    bottom.annotate('$\\Omega/\\gamma_0$', (0, 0), xycoords='axes fraction', xytext=(-6, -30),
                    textcoords='offset points', ha='right', va='top', fontsize=6.3, color=MUTED)
    for i, level in enumerate(order.level):
        marker = LEVEL_TAGS[naming][level]
        top.annotate(marker, (i, 1), xycoords=('data', 'axes fraction'), xytext=(0, 2), textcoords='offset points',
                     ha='center', va='bottom', fontsize=6.3, color=MUTED)
    _legend(fig, keys, ncol=6, y=1.0, lines=False)   # left to right, as the markers in each scenario
    fig.tight_layout(h_pad=0.8)
    _save(fig, 'dependence_ladder', OUT_REPORT if naming == 'report' else OUT)


# ---------------------------------------------------------------------------------------------- tradeoff

def _scatter(ax, cells, keys, xmax=None):
    """Coverage (with a 95% Monte Carlo bar) against relative margin, one marker per method."""
    _target(ax, label=False)
    ax.axvline(1, color=AXIS, lw=0.7, zorder=1)
    for key in keys:
        row = cells[cells.key == key]
        if row.empty:
            continue
        row = row.iloc[0]
        _, colour, marker = STYLE[key]
        size = 8 if marker == '*' else (6 if key in ('ewc', 'ppi_sn') else 5)
        ax.errorbar(row.margin_rel, 100 * row.coverage, yerr=196 * row.mc_se, fmt=marker, color=colour,
                    ms=size, elinewidth=0.7, capsize=0, mec='white', mew=0.5,
                    zorder=4 if key in ('ewc', 'ppi_sn') else 3)
    _axes(ax, grid='both')
    if xmax:
        ax.set_xlim(0, xmax)


def tradeoff():
    """Coverage against margin in the most persistent scenario of each level."""
    plt = _pyplot()
    table = scenarios()
    panels = [('Level 1', 'AR 0.6\n+ regimes'), ('Level 1.5', 'strong,\npersistent'),
              ('Level 2', 'persistent\npayoff, s = 2')]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6), sharey=True)
    xmax = 1.05 * table[table.key.isin(Y_ONLY + ['oracle'])].margin_rel.max()
    for ax, (level, scenario) in zip(axes, panels):
        cells = table[(table.level == level) & (table.scenario == scenario)]
        _scatter(ax, cells, Y_ONLY + ['oracle'], xmax=max(1.6, xmax))
        ratio = cells.ratio.iloc[0]
        name = scenario.replace('\n', ' ')
        ax.set_title(f'{level}: {name}\n$\\Omega/\\gamma_0 = {ratio:.1f}$', loc='left')
        ax.set_xlabel('margin / true-variance margin')
    axes[0].set_ylabel('coverage (%)')
    lo = 100 * (table[table.key.isin(Y_ONLY)].coverage - 1.96 * table.mc_se).min()
    axes[0].set_ylim(10 * np.floor(lo / 10), 100)
    axes[-1].annotate(f'{LEVEL:g}%', (1, LEVEL), xycoords=('axes fraction', 'data'), xytext=(2, 0),
                      textcoords='offset points', va='center', fontsize=6.5, color=MUTED)
    _legend(fig, LEGEND_Y_ONLY, ncol=4, y=1.0, lines=False)
    fig.tight_layout(w_pad=1.0)
    _save(fig, 'tradeoff')


# -------------------------------------------------------------------------- outside data, simulated series

P4_DESIGNS = [('no_signal', 'no signal'), ('linear_0.3', 'linear\n$R^2 = 0.3$'), ('linear_0.6', 'linear\n$R^2 = 0.6$'),
              ('quadratic_0.3', 'quadratic\n$R^2 = 0.3$'), ('quadratic_0.6', 'quadratic\n$R^2 = 0.6$')]
NAMES_P4 = {'hac': 'hac', 'ewc': 'ewc', 'sn': 'sn', 'ppi++': 'ppi', 'ppi++_sn': 'ppi_sn', 'ppi++_ewc': 'ppi_ewc'}


def part4_level1(m=400):
    """Outside data on simulated series: coverage and margin relative to HAC, without and with a persistent X_t."""
    plt = _pyplot()
    table = pd.read_csv(RESULTS / 'coverage_outside.csv')
    # EWC and EWC PPI++ come from coverage_outside_ewc.py, on the same simulated series.
    extra = pd.read_csv(RESULTS / 'coverage_outside_ewc.csv')
    table = pd.concat([table, extra[extra.method.isin(['ewc', 'ppi++_ewc'])]], ignore_index=True)
    table = table[(table.n == N) & (table.m == m) & table.method.isin(NAMES_P4)]
    table = table.assign(key=table.method.map(NAMES_P4))
    hac = table[table.key == 'hac'].set_index(['x_ar', 'design']).margin
    table['margin_rel'] = table.margin.to_numpy() / hac.reindex(
        pd.MultiIndex.from_frame(table[['x_ar', 'design']])).to_numpy()
    keys = ['hac', 'sn', 'ewc', 'ppi', 'ppi_sn', 'ppi_ewc']
    offsets = dict(zip(keys, np.linspace(-0.3, 0.3, len(keys))))
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.0), sharex=True, sharey='row',
                             gridspec_kw={'height_ratios': [1.15, 1]})
    for col, (x_ar, title) in enumerate([(0.0, 'Summaries $X_t$ not persistent'),
                                         (0.9, 'Summaries $X_t$ persistent (AR 0.9)')]):
        top, bottom = axes[0, col], axes[1, col]
        _target(top, label=col == 1)
        bottom.axhline(1, color=MUTED, lw=0.7, zorder=1)
        for key in keys:
            _, colour, marker = STYLE[key]
            cell = (pd.DataFrame({'design': [d for d, _ in P4_DESIGNS]})
                    .merge(table[(table.x_ar == x_ar) & (table.key == key)], on='design', how='left'))
            x = np.arange(len(P4_DESIGNS)) + offsets[key]
            top.errorbar(x, 100 * cell.coverage, yerr=196 * cell.mc_se, fmt=marker, color=colour, ms=5,
                         elinewidth=0.6, capsize=0, mec='white', mew=0.4)
            bottom.plot(x, cell.margin_rel, marker, color=colour, ms=5, mec='white', mew=0.4)
        top.set_title(title, loc='left')
        for ax in (top, bottom):
            _axes(ax)
        bottom.set_xticks(range(len(P4_DESIGNS)), [label for _, label in P4_DESIGNS])
        bottom.set_xlabel('link between $Y_t$ and the summaries', labelpad=3)
    axes[0, 0].set_ylabel('coverage (%)')
    axes[1, 0].set_ylabel('margin / HAC margin')
    axes[1, 0].set_ylim(0, None)
    _legend(fig, ['hac', 'ppi', 'sn', 'ppi_sn', 'ewc', 'ppi_ewc'], ncol=3, y=1.0, lines=False)
    fig.tight_layout(h_pad=0.8, w_pad=1.0)
    _save(fig, 'part4_level1')


# ------------------------------------------------------------------------ outside data, simulated panels

NAMES_P4L2 = {'hac': 'hac', 'ewc': 'ewc', 'sn': 'sn', 'ppi++': 'ppi', 'ppi++_sn': 'ppi_sn',
              'ppi++_oracle': 'ppi_oracle', 'ppi++_mlp': 'ppi', 'ppi++_mlp_sn': 'ppi_sn',
              'ppi++_mlp_oracle': 'ppi_oracle', 'oracle': 'oracle', 'ppi++_ewc': 'ppi_ewc',
              'ppi++_mlp_ewc': 'ppi_ewc'}


def ewc_from_timelines(design, settings=None):
    """EWC on the preview Y_t saved by level2_outside.py (for timelines saved before it had EWC): coverage
    of the one-sided 90% bound, its Monte Carlo se and the mean margin, against the study's theta*."""
    settings = settings or Settings()
    with np.load(RESULTS / 'level2_outside.npz') as saved:
        y = saved[f'{design}_y'][:, -N:]
    if np.isnan(y).any():
        raise ValueError('the last n months of a timeline must all have Y_t')
    theta = pd.read_csv(RESULTS / 'level2_outside_oracle.csv').set_index('design').theta[design]
    bounds = np.array([tuple(ewc_ci(series, df=settings.ewc_terms, level=settings.confidence,
                                    sided=settings.sided))[::2] for series in y])
    rate = (bounds[:, 1] <= theta).mean()
    return {'method': 'ewc', 'coverage': rate, 'mc_se': np.sqrt(rate * (1 - rate) / len(y)),
            'margin': (bounds[:, 0] - bounds[:, 1]).mean()}


def part4_level2():
    """Outside data on simulated panels: market summaries, and Z imputed from B by the network."""
    plt = _pyplot()
    outside = pd.read_csv(RESULTS / 'level2_outside.csv')
    outside = outside[outside.design == 'regime_persistent']
    if 'ewc' not in set(outside.method):
        outside = pd.concat([outside, pd.DataFrame([{**ewc_from_timelines('regime_persistent'),
                                                     'design': 'regime_persistent'}])], ignore_index=True)
    impute = pd.read_csv(RESULTS / 'level2_impute.csv')
    realistic = pd.read_csv(RESULTS / 'level2_impute_realistic.csv')
    panels = [(outside, 'regime_persistent', 'Market summaries $X_t$,\npersistent volatility regimes'),
              (impute, 'nonlinear_link', 'Network imputation of $Z$,\nnon-linear link (small panel)'),
              (realistic, 'realistic_link', 'Network imputation of $Z$,\nreal-data dimensions')]
    keys = ['hac', 'sn', 'ewc', 'ppi', 'ppi_sn', 'ppi_ewc', 'ppi_oracle', 'oracle']
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.75), sharey=True)
    for ax, (table, design, title) in zip(axes, panels):
        cells = table[(table.design == design) & table.method.isin(NAMES_P4L2)].copy()
        cells['key'] = cells.method.map(NAMES_P4L2)
        cells['margin_rel'] = cells.margin / cells.loc[cells.key == 'oracle', 'margin'].iloc[0]
        _scatter(ax, cells, keys, xmax=1.3)
        ax.set_title(title, loc='left')
        ax.set_xlabel('margin / true-variance margin')
    axes[0].set_ylabel('coverage (%)')
    axes[0].set_ylim(50, 100)
    axes[-1].annotate(f'{LEVEL:g}%', (1, LEVEL), xycoords=('axes fraction', 'data'), xytext=(2, 0),
                      textcoords='offset points', va='center', fontsize=6.5, color=MUTED)
    # Two legend rows: intervals from Y_t only, then those that also use the outside months.
    _legend(fig, ['hac', 'ppi', 'sn', 'ppi_sn', 'ewc', 'ppi_ewc', 'oracle', 'ppi_oracle'], ncol=4, y=1.0,
            lines=False)
    fig.tight_layout(w_pad=1.0)
    _save(fig, 'part4_level2')


FIGURES = {'level1_by_n': level1_by_n, 'dependence_ladder': dependence_ladder,
           'dependence_ladder_report': lambda: dependence_ladder('report'), 'tradeoff': tradeoff,
           'part4_level1': part4_level1, 'part4_level2': part4_level2}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--only', nargs='+', choices=sorted(FIGURES), help='draw only these figures')
    args = parser.parse_args()
    for name in args.only or FIGURES:
        FIGURES[name]()


if __name__ == '__main__':
    main()
