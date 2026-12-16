"""Figures of the boundary studies (scripts/boundaries.py).

Run: pixi run python scripts/boundary_figures.py [--only NAME ...]
     -> report/figures/final/boundary_<name>.pdf

  preview      S1, S4  coverage against n, and the smallest gain the main bound detects
  dependence   S6      coverage against the dependence ratio Omega / gamma_0
  level        S3      false and correct buys at one-sided 80, 90, 95, 97.5 and 99.5%
  window       S2      theta*, dependence and power against the training window
  redundancy   S5      the value of Z as it overlaps with the baseline features
  stress       S7      coverage and margin when one thing in the default panel changes
"""
import argparse
import re

import numpy as np
import pandas as pd
from boundaries import SAMPLE_SIZES
from report_figures import (
    INK,
    INK_2,
    LEVEL,
    MUTED,
    NAMES_L1,
    RESULTS,
    STYLE,
    Y_ONLY,
    _axes,
    _legend,
    _pyplot,
    _save,
    _target,
)
from report_figures import WIDTH as TEXT_WIDTH

# Lines that are scenarios, not methods: ink tones with their own dash and marker.
SCENARIO = [(INK, '-', 'o'), (INK_2, '--', 's'), (MUTED, ':', '^')]
LEGEND = ['ewc', 'hac', 'sn', 'andrews', 'boot', 'naive', 'oracle']


def _read(study):
    path = RESULTS / f'boundaries_{study}.csv'
    if not path.exists():
        raise SystemExit(f'{path} is missing: run `pixi run python scripts/boundaries.py {study}`')
    table = pd.read_csv(path, keep_default_na=False, na_values=[''])   # keep the design 'null'
    if 'method' in table:
        table = table[table.method.isin(NAMES_L1)].assign(key=lambda d: d.method.map(NAMES_L1))
    return table


def _method_line(ax, x, y, key, yerr=None):
    _, colour, marker = STYLE[key]
    kw = {'color': colour, 'marker': marker, 'zorder': 3 if key == 'ewc' else 2,
          'lw': 1.8 if key == 'ewc' else (0.9 if key == 'oracle' else 1.2),
          'markersize': 6 if marker == '*' else 4.2}
    if yerr is None:
        ax.plot(x, y, **kw)
    else:
        ax.errorbar(x, y, yerr=yerr, elinewidth=0.6, capsize=0, **kw)


def _scenario_line(ax, x, y, i, label=None, yerr=None):
    colour, dash, marker = SCENARIO[i]
    ax.errorbar(x, y, yerr=yerr, color=colour, ls=dash, marker=marker, lw=1.3, markersize=4,
                elinewidth=0.6, capsize=0, label=label)


def _band(reps):
    return 1.96 * 100 * np.sqrt(LEVEL / 100 * (1 - LEVEL / 100) / reps)


def _reps(cell):
    row = cell[(cell.coverage > 0) & (cell.coverage < 1)].iloc[0]
    return row.coverage * (1 - row.coverage) / row.mc_se ** 2


# Title and self-contained caption (setup, then take-away) printed on each figure.
FRAMES = {
    'preview': (
        'How many measured months does the bound need?',
        ('Setup: measured months $n$ are the months in which the gain $Y_t$ of Z is measured: the preview minus '
        'the first 60 months used to train the model (ours: 2005 to 2019, $n$ = 180). Level 1 series with a known '
        'mean: 2000 stored series of 360 months, cut to their first $n$ months, $n$ = 12 to 360, for three levels '
        'of dependence between months. Left and middle: share of one-sided 90% lower bounds below the true mean '
        '(target 90%). Right: smallest true gain, in units of sd($Y_t$), that the main bound (EWC) detects 80% of '
        'the time.'),
        ('Take-away: EWC is within 1.5 points of 90% from about 36 months with AR 0.3 and from about 120 months '
        'with AR 0.6, while naive, HAC and the bootstrap stay too low under dependence. With our 180 months, gains '
        'below 0.16 to 0.32 sd are not reliably detected; with 60 months this threshold is 1.6 to 1.8 times '
        'larger.')),
    'dependence': (
        'How much dependence between months can each bound handle?',
        ('Setup: series with a known dependence $\\Omega/\\gamma_0$ (1 = independent months; 10 = 180 months carry '
        'as much information as 18 independent ones), $n$ = 180, 2000 stored series per point. Left: short memory '
        '(Level 1, AR series). Right: strong persistence, from slowly drifting features (Level 1.5). Share of one-sided '
        '90% lower bounds below the true mean.'),
        ('Take-away: the naive bound fails as soon as months are dependent, HAC from $\\Omega/\\gamma_0$ of about 2 '
        'and the bootstrap from about 4. EWC stays above 88% up to about 7 with short memory but only up to about '
        '4 with strong persistence (86% at 7, 81% at 11), where self-normalised is the most robust (87% at 7, 85% at '
        '11). Estimating $\\Omega/\\gamma_0$ on the real data tells us which bound to trust.')),
    'level': (
        'What does the confidence level change for the buy decision?',
        ('Setup: rule "buy Z if the one-sided lower bound is above 0", at one-sided 80, 90, 95, 97.5 and 99.5% '
        '(the rule: 90%, dotted), $n$ = 180. Left: Z is worthless (Level 1, AR 0.6, 2000 stored series), so every '
        'buy is a mistake; an honest bound at level $L$ buys it a share 1 $-$ $L$ of the time (dashed target). '
        'Middle: Z is worth 0.2 sd($Y_t$) (same design). Right: Z has value in the full pipeline simulation '
        '(Level 2, drifting signal, 500 stored panels). Black stars use the true variance: the most an honest '
        'bound can buy.'),
        ('Take-away: EWC hits the false-buy target at every level (11% at 90%) and buys as often as the '
        'true-variance bound (54% against 52% at 0.2 sd). Naive and HAC buy more only because they are too narrow: '
        'naive buys a worthless Z 27% of the time at 90%. In the pipeline panel EWC is too narrow under drift, '
        'hence above the stars (77% against 64%). The 90% level doubles the correct buys of the earlier rule '
        '(97.5%: 26% to 54%) for false buys of 11% instead of 3%.')),
    'window': (
        'Does the training window matter?',
        ('Setup: full pipeline simulation (Level 2), 100 panels per point (at $\\ell$ = 60: the 500 stored panels of '
        'the default and drifting Z). The preview is fixed at 2000 to 2019, so a training window of $\\ell$ months '
        'leaves $n$ = 240 $-$ $\\ell$ measured months. Three kinds of Z: default, half strength, and with a payoff '
        'that drifts over time. Panels: true value $\\theta^*$, dependence of $Y_t$ on past months '
        '($\\Omega/\\gamma_0$), coverage of the one-sided 90% EWC bound, how often EWC buys. Dotted line = our '
        '$\\ell$ = 60.'),
        ('Take-away: for a strong Z the window barely matters (always bought). A weak Z is hidden by a short window '
        '($\\theta^*$ 0.4e-3 at $\\ell$ = 24 against 0.9e-3 at 60; bought 26% of the time against 70%), and 120 adds '
        'little (78%) for 60 fewer measured months. With a drifting Z the EWC bound is somewhat too narrow at every '
        'window (85 to 93%; with 100 panels, about $\\pm$3 points). This supports our 60 months.')),
    'redundancy': (
        'What if Z overlaps with the features we already have?',
        ('Setup: Z is made correlated (correlation $c$) with the existing features. Left: true value of Z relative '
        'to no overlap, exact (Level 1.5) and in the full pipeline (Level 2). Right: chance of buying Z with 180 '
        'months and a calibrated one-sided 90% bound, for Z at full, half and quarter strength.'),
        ('Take-away: overlap erodes the value of Z quickly: half is gone at $c$ = 0.6 and 85% at 0.9, and the '
        'pipeline loses more than theory predicts (60% at 0.6, all at 0.9). A strong Z is still bought up to '
        '$c$ = 0.95, a Z at half strength up to 0.85, while a quarter-strength Z is bought less than 80% of the time '
        'even without overlap. Measuring $c$ on the real data helps explain a "do not buy".')),
    'stress': (
        'Does the main bound hold on more realistic data?',
        ('Setup: full pipeline simulation (Level 2), $n$ = 180: 100 panels per design (default: the 500 stored '
        'panels). Each design changes one thing to look more like the real data. Top: share of one-sided 90% lower '
        'bounds below the true value (bars = simulation uncertainty). Bottom: margin (estimate minus bound) '
        'relative to the ideal bound that uses the true variance.'),
        ('Take-away: EWC covers 88 to 94% with a margin of 0.83 to 1.05 of the ideal in every design. Naive, HAC and '
        'the bootstrap are about 10% too narrow, 25% with the real-data dimensions, where EWC is 17% too narrow '
        'and self-normalised has the ideal margin. The real-data dimensions are the hardest case.')),
}


def _visible_length(text):
    """Characters as printed: mathtext commands count as one, markup as none."""
    return len(re.sub(r'[${}_^]', '', re.sub(r'\\[a-zA-Z]+', 'x', text)))


def _wrap(text, width):
    lines, line = [], ''
    for word in text.split():
        if line and _visible_length(f'{line} {word}') > width:
            lines.append(line)
            line = word
        else:
            line = f'{line} {word}'.strip()
    return '\n'.join(lines + [line])


def _frame(fig, name, size=7.0):
    """Title above everything and the caption below, as one centred block of left-aligned lines."""
    title, setup, takeaway = FRAMES[name]
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    height = fig.get_figheight()
    centre = (box.x0 + box.x1) / 2 / fig.get_figwidth()
    fig.text(centre, box.y1 / height + 0.14 / height, title, ha='center', va='bottom', fontsize=9.5,
             fontweight='bold')
    width = int(TEXT_WIDTH * 72 / (0.5 * size))                    # about 0.5 em per character
    caption = f'{_wrap(setup, width)}\n{_wrap(takeaway, width)}'
    fig.text(centre, box.y0 / height - 0.08 / height, caption, ha='center', va='top', multialignment='left',
             fontsize=size, color=INK, linespacing=1.35)


# ----------------------------------------------------------------------------------------------- S1, S4

PREVIEW_TITLES = {'iid': 'i.i.d.', 'full': 'AR 0.3, regimes, $t_5$', 'strong_ar': 'AR 0.6, regimes, $t_5$'}


def preview():
    """S1 and S4: coverage against the measured months n for two designs, and the smallest gain detected 80% of the time."""
    plt = _pyplot()
    table = _read('preview')
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.4))
    for ax, design in zip(axes[:2], ('full', 'strong_ar')):
        cell = table[table.design == design]
        _target(ax, half_band=_band(_reps(cell)), label=design == 'strong_ar')
        for key in Y_ONLY + ['oracle']:
            line = cell[cell.key == key].sort_values('n')
            _method_line(ax, line.n, 100 * line.coverage, key)
        ax.set_title(f'Coverage: {PREVIEW_TITLES[design]}', loc='left')
        ax.set_ylim(60, 100)
    axes[0].set_ylabel('coverage (%)')
    ax = axes[2]
    for i, design in enumerate(('iid', 'full', 'strong_ar')):
        line = table[(table.design == design) & (table.key == 'ewc')].sort_values('n')
        _scenario_line(ax, line.n, line.mde, i, label=PREVIEW_TITLES[design].split(',')[0])
    ax.axvline(180, color=MUTED, lw=0.6, ls=':')
    ax.annotate('our preview', (180, 0), xycoords=('data', 'axes fraction'), xytext=(3, 3),
                textcoords='offset points', fontsize=6.3, color=MUTED, va='bottom')
    ax.set_title('Smallest gain bought 80% of the time', loc='left')
    ax.set_ylabel('gain / sd($Y_t$), EWC $\\nu = 8$')
    ax.set_ylim(0, 0.95)                                 # room for the legend top right
    ax.legend(loc='upper right', fontsize=6.5, handlelength=2.2)
    for ax in axes:
        _axes(ax)
        ax.set_xlabel('measured months $n$ (log scale)')
        ax.set_xscale('log')
        ticks = [n for n in SAMPLE_SIZES if n not in (36, 90, 120, 240)]   # keep the labels apart
        ax.set_xticks(ticks, [str(n) for n in ticks])
        ax.set_xticks([], minor=True)
    _legend(fig, LEGEND, ncol=4, y=1.0)
    fig.tight_layout(w_pad=1.0)
    _frame(fig, 'preview')
    _save(fig, 'boundary_preview')


# --------------------------------------------------------------------------------------------------- S6

def dependence():
    """S6: coverage of each method against the dependence ratio Omega / gamma_0, for the two simulators."""
    plt = _pyplot()
    table = _read('dependence')
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.5), sharey=True)
    titles = {'Level 1': 'Level 1: AR($\\phi$) series, regimes, $t_5$',
              'Level 1.5': 'Level 1.5: persistent VAR features, strong signal'}
    for ax, (level, title) in zip(axes, titles.items()):
        cell = table[table.level_name == level]
        _target(ax, half_band=_band(_reps(cell)), label=level == 'Level 1.5')
        for key in Y_ONLY + ['oracle']:
            line = cell[cell.key == key].sort_values('omega_ratio')
            _method_line(ax, line.omega_ratio, 100 * line.coverage, key)
        ax.set_xscale('log')
        ticks = [1, 2, 5, 10, 20]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_title(title, loc='left')
        ax.set_xlabel('dependence $\\Omega / \\gamma_0$ (exact, log scale)')
        ax.set_ylim(bottom=40)
        _axes(ax)
    axes[0].set_ylabel('coverage (%)')
    _legend(fig, LEGEND, ncol=4, y=1.0)
    fig.tight_layout(w_pad=1.0)
    _frame(fig, 'dependence')
    _save(fig, 'boundary_dependence')


# --------------------------------------------------------------------------------------------------- S3

def level():
    """S3: false and correct buys of the EWC bound at each one-sided level."""
    plt = _pyplot()
    table = _read('level')
    levels = sorted(table.confidence.unique())
    x = np.arange(len(levels))   # the four levels, evenly spaced
    level1 = table[(table.level_name == 'Level 1') & (table.design == 'strong_ar')]
    panels = [
        (level1, 'buy', 'False buys, $\\theta = 0$ (L1)'),
        (level1, 'buy_at_02sd', 'Correct buys, $\\theta = 0.2$ sd (L1)'),
        (table[(table.level_name == 'Level 2') & (table.design == 'signal_1')], 'buy',
         'Correct buys, pipeline (L2)'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.5))
    for i, (ax, (cell, column, title)) in enumerate(zip(axes, panels)):
        if i == 0:
            ax.plot(x, 100 * (1 - np.array(levels)), color=MUTED, lw=0.9, ls='--', zorder=1)
            ax.annotate('dashed: target 1 $-$ level', (0.98, 0.9), xycoords='axes fraction',
                        fontsize=6, color=MUTED, ha='right')
        ax.axvline(list(levels).index(LEVEL / 100), color=MUTED, lw=0.6, ls=':')
        for key in Y_ONLY + ['oracle']:
            line = cell[cell.key == key].sort_values('confidence')
            _method_line(ax, x, 100 * line[column], key)
        ax.set_title(title, loc='left')
        ax.set_xticks(x, [f'{100 * v:g}%' for v in levels])
        ax.set_xlabel('one-sided level (dotted: the rule)')
        ax.set_ylim(bottom=0)
        _axes(ax)
    axes[0].set_ylabel('buy rate (%)')
    _legend(fig, LEGEND, ncol=4, y=1.0)
    fig.tight_layout(w_pad=1.0)
    _frame(fig, 'level')
    _save(fig, 'boundary_level')


# --------------------------------------------------------------------------------------------------- S2

WINDOW_TITLES = {'default': 'default panel', 'weak': 'weaker $Z$ (half)', 'drift': 'drifting payoff of $Z$'}


def window():
    """S2: theta*, dependence, coverage and buys against the training window, preview fixed."""
    plt = _pyplot()
    table = _read('window')
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH, 2.3))
    for i, design in enumerate(WINDOW_TITLES):
        cell = table[table.design == design].sort_values('window')
        ewc = cell[cell.key == 'ewc']
        _scenario_line(axes[0], ewc.window, 1e3 * ewc.theta, i, WINDOW_TITLES[design], yerr=1.96e3 * ewc.theta_se)
        _scenario_line(axes[1], ewc.window, ewc.omega_ratio, i)
        _scenario_line(axes[2], ewc.window, 100 * ewc.coverage, i, yerr=196 * ewc.mc_se)
        _scenario_line(axes[3], ewc.window, 100 * ewc.buy, i)
    _target(axes[2], label=False)
    axes[1].axhline(1, color=MUTED, lw=0.6)
    titles = ['$\\theta^*$ ($\\times 10^{-3}$)', '$Y_t$ dependence, $\\Omega / \\gamma_0$', 'EWC coverage (%)', 'EWC buys (%)']
    axes[2].set_ylim(70, 100)
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc='left')
        ax.set_xticks(sorted(table.window.unique()))
        ax.set_xlabel('training window $\\ell$')
        ax.axvline(60, color=MUTED, lw=0.6, ls=':')
        _axes(ax)
    axes[0].axhline(0, color=MUTED, lw=0.6)
    axes[3].set_ylim(-3, 103)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=2.4)
    fig.tight_layout(w_pad=0.8)
    _frame(fig, 'window')
    _save(fig, 'boundary_window')


# --------------------------------------------------------------------------------------------------- S5

def redundancy():
    """S5: the value of Z as it overlaps with B, exact and in the pipeline, and the chance of buying it."""
    plt = _pyplot()
    table = pd.read_csv(RESULTS / 'boundaries_redundancy.csv')
    exact, pipe = table[table.level_name == 'Level 1.5'], table[table.level_name == 'Level 2']
    full = exact[exact.signal_scale == 1.0]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.4))
    ax = axes[0]
    ax.plot(full.corr_zb, full.theta_rel, color=INK, lw=1.4, label='Level 1.5, exact')
    ax.errorbar(pipe.corr_zb, pipe.theta_rel, yerr=1.96 * pipe.se / pipe.theta.iloc[0], fmt='s', color=INK_2,
                ms=4.5, elinewidth=0.6, capsize=0, label='Level 2, pipeline (oracle $\\theta^*$)')
    ax.set_ylim(bottom=0)
    ax.set_title('Value of $Z$ relative to no overlap', loc='left')
    ax.set_ylabel('$\\theta(c) / \\theta(0)$')
    ax.legend(loc='lower left', fontsize=6.5)
    ax = axes[1]
    for i, scale in enumerate(sorted(exact.signal_scale.unique(), reverse=True)):
        line = exact[exact.signal_scale == scale]
        label = 'Z at full strength' if scale == 1 else f'Z at {scale:g} of its strength'
        ax.plot(line.corr_zb, 100 * line.power_n180, color=SCENARIO[i][0], ls=SCENARIO[i][1], lw=1.4,
                label=f'{label} (exact)')
    ax.plot(pipe.corr_zb, 100 * pipe.power_n180, 's', color=INK_2, ms=4.5, label='pipeline, full strength')
    ax.set_ylim(-3, 103)
    ax.legend(loc='lower left', fontsize=6.3)
    ax.set_title('Chance of buying at $n = 180$ (calibrated bound)', loc='left')
    ax.set_ylabel('buy rate (%)')
    for ax in axes:
        ax.set_xlabel('correlation $c$ of $Z$ with the baseline features')
        _axes(ax)
    fig.tight_layout(w_pad=1.2)
    _frame(fig, 'redundancy')
    _save(fig, 'boundary_redundancy')


# --------------------------------------------------------------------------------------------------- S7

STRESS_LABELS = {'default': 'default\npanel', 'fat_tails': 'fat tails\n($t_5$)', 'missing_z': '50% of $Z$\nmissing',
                 'real_dims': 'real-data\ndimensions', 'costs_30bp': 'costs\n30 bp'}


def stress():
    """S7: coverage and margin of each method when one thing in the default panel changes."""
    plt = _pyplot()
    table = _read('stress')
    designs = [d for d in STRESS_LABELS if d in set(table.design)]
    offsets = dict(zip(Y_ONLY, np.linspace(-0.3, 0.3, len(Y_ONLY))))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(TEXT_WIDTH, 3.6), sharex=True,
                                      gridspec_kw={'height_ratios': [1.25, 1]})
    _target(top)
    bottom.axhline(1, color=MUTED, lw=0.7, zorder=1)
    for key in Y_ONLY:
        _, colour, marker = STYLE[key]
        cell = table[table.key == key].set_index('design').reindex(designs)
        x = np.arange(len(designs)) + offsets[key]
        size = 5 if key == 'ewc' else 4
        top.errorbar(x, 100 * cell.coverage, yerr=196 * cell.mc_se, fmt=marker, color=colour, ms=size,
                     elinewidth=0.6, capsize=0, mec='white', mew=0.4, zorder=3 if key == 'ewc' else 2)
        bottom.plot(x, cell.margin_rel, marker, color=colour, ms=size, mec='white', mew=0.4)
    for ax in (top, bottom):
        _axes(ax)
    top.set_ylabel('coverage (%)')
    bottom.set_ylabel('margin / true-variance margin')
    info = table[table.key == 'ewc'].set_index('design').reindex(designs)
    ticks = [f'{STRESS_LABELS[d]}\n\n$\\theta^*$ {1e3 * info.theta[d]:.1f}e-3\n$\\Omega/\\gamma_0$ {info.omega_ratio[d]:.2f}'
             for d in designs]
    bottom.set_xticks(range(len(designs)), ticks, fontsize=6.3, linespacing=1.15)
    _legend(fig, Y_ONLY, ncol=6, y=1.0, lines=False)
    fig.tight_layout(h_pad=0.8)
    _frame(fig, 'stress')
    _save(fig, 'boundary_stress')


FIGURES = {'preview': preview, 'dependence': dependence, 'level': level, 'window': window,
           'redundancy': redundancy, 'stress': stress}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--only', nargs='+', choices=sorted(FIGURES), default=None)
    args = parser.parse_args()
    for name in args.only or FIGURES:
        FIGURES[name]()


if __name__ == '__main__':
    main()
