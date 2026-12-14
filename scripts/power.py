"""Power of the Part 0 rule (type II error): how many measured months are needed to detect a given true
improvement with probability 80%? (tutors' question, 1 December 2026)

Run: SCORE_WORKERS=16 pixi run python scripts/power.py        (after `scripts/stock.py build`)
     -> data/results/power_mde.csv, data/results/power_months.csv, report/figures/final/power.pdf
In code: mde_table(stock_names, n_grid)       ->  one row per scenario, n and method
         months_needed(table, effects)        ->  one row per scenario, method and effect
         mde_plugin(omega, n, df)             ->  the formula used on the real data (final_run.py)

The rule buys Z when the one-sided 90% lower bound is above 0. A false buy (type I) happens when Z is
worthless and the bound is above 0; a missed buy (type II) when Z has value and the bound is at or
below 0. For each stored scenario (scripts/stock.py), each number n of measured months (the first n
months of every stored series) and each method, the bound is computed once. The methods are
location-equivariant: on the same noise with true mean d instead of theta, every bound moves by
d - theta, so Z is bought iff d > theta - low. Hence, from the single quantity D = theta - low:
    false buys at d = 0     P(D < 0) = 1 - coverage
    power at d              P(D < d)
    mde (80% power)         the 80% quantile of D: the smallest improvement bought 4 times out of 5
    months needed for d     the smallest n with mde(n) <= d (log-linear interpolation on the grid)
Improvements are in units of sd(Y_t), so scenarios with different scales compare.

On the real data the mde cannot be simulated; final_run.py uses the plug-in formula
    mde(n) = (t_{0.90, nu} + t_{0.80, nu}) sqrt(Omega_hat / n),
with Omega_hat the EWC long-run variance of the whole measured series and nu = 8. Its median over the
stored series is reported next to the simulated EWC mde (column mde_plugin) to check it.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from boundaries import compared
from coverage import FINAL, POWER, evaluate
from inference import t_critical_value, two_sided_level

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
N_GRID = (12, 24, 36, 48, 60, 90, 120, 180, 240, 360)
SCENARIOS = {   # stored scenario: label (dependence in brackets on the figure)
    'L1 iid': 'L1 i.i.d.',
    'L1 full': 'L1 AR 0.3',
    'L1 strong_ar': 'L1 AR 0.6',
    'L1.5 strong_persistent': 'L1.5 persistent signal',
    'L2 iid': 'L2 default panel',
    'L2 signal_1': 'L2 drifting payoff s=1',
    'L2 signal_2': 'L2 drifting payoff s=2',
}
# The final report numbers the levels 1, 2, 3 (notes: 1, 1.5, 2); its copy of the figure uses these labels.
REPORT_SCENARIOS = {
    'L1 iid': 'L1 i.i.d.',
    'L1 full': 'L1 AR 0.3',
    'L1 strong_ar': 'L1 AR 0.6',
    'L1.5 strong_persistent': 'L2 persistent signal',
    'L2 iid': 'L3 default panel',
    'L2 signal_1': 'L3 drifting payoff s=1',
    'L2 signal_2': 'L3 drifting payoff s=2',
}
METHODS = ('ewc_df8', 'self_norm', 'hac_andrews', 'boot_rule', 'naive', 'oracle')
EFFECTS = (0.1, 0.2, 0.3, 0.5)            # improvements d / sd(Y_t) of the months table


def plugin_factor(df, level=FINAL.confidence, power=POWER):
    """t_{level, df} + t_{power, df}: the mde of a one-sided bound in standard errors."""
    return t_critical_value(two_sided_level(level, 'lower'), df) + t_critical_value(two_sided_level(power, 'lower'), df)


def mde_plugin(omega, n, df=FINAL.ewc_terms):
    """Plug-in mde of the EWC bound with n measured months and long-run variance omega."""
    return plugin_factor(df) * np.sqrt(omega / n)


def mde_cell(name, n, methods=METHODS):
    """Rows of one scenario and n: coverage, false-buy rate at d = 0, mde (absolute and / sd(Y_t)), and
    for EWC the median plug-in mde over the series."""
    from stock import load
    s = load(name)
    y = s.first(n)
    functions = compared(s.omega_at(n), n)
    rows = []
    for method in methods:
        values = evaluate(functions[method], y)
        d = s.theta - values[:, 2]
        row = {'scenario': name, 'n': n, 'method': method, 'theta': s.theta, 'sd_y': s.sd_y,
               'ratio': s.ratio_at(n), 'coverage': float((d >= 0).mean()), 'false_buy_at_0': float((d < 0).mean()),
               'mde': float(np.quantile(d, POWER))}
        if method == 'ewc_df8':
            row['mde_plugin'] = float(np.median(plugin_factor(FINAL.ewc_terms) * values[:, 1]))
        if np.isfinite(s.theta_se) and s.theta_se > 0:
            row['buy_at_theta'] = float((d < s.theta).mean())   # Level 2: power to detect the design's own Z
        rows.append(row)
    return rows


def mde_table(names=tuple(SCENARIOS), n_grid=N_GRID, methods=METHODS):
    """mde_cell for every scenario and n (n up to the stored length)."""
    from stock import load
    rows = []
    for name in names:
        n_max = load(name).n_max
        for n in n_grid:
            if n <= n_max:
                rows += mde_cell(name, n, methods)
                print(f'  {name} n = {n}', flush=True)
    table = pd.DataFrame(rows)
    table['mde_sd'] = table.mde / table.sd_y
    return table


def months_needed(table, effects=EFFECTS):
    """One row per scenario, method and improvement d (in sd(Y_t)): the smallest n of the grid whose mde is
    at most d, and n interpolated log-linearly between grid points (NaN beyond the largest n)."""
    rows = []
    for (name, method), cell in table.groupby(['scenario', 'method'], sort=False):
        cell = cell.sort_values('n')
        n, mde = cell.n.to_numpy(), cell.mde_sd.to_numpy()
        for d in effects:
            ok = np.flatnonzero(mde <= d)
            grid = int(n[ok[0]]) if len(ok) else np.nan
            months = np.nan
            if len(ok) and ok[0] == 0:
                months = float(n[0])
            elif len(ok):
                i = ok[0]   # mde[i - 1] > d >= mde[i]: interpolate log n linearly in log mde
                w = (np.log(mde[i - 1]) - np.log(d)) / (np.log(mde[i - 1]) - np.log(mde[i]))
                months = float(np.exp(np.log(n[i - 1]) + w * (np.log(n[i]) - np.log(n[i - 1]))))
            rows.append({'scenario': name, 'method': method, 'effect_sd': d, 'months_grid': grid,
                         'months': months, 'ratio': cell.ratio.iloc[-1]})
    return pd.DataFrame(rows)


def plot(table, path, labels=SCENARIOS):
    """Left: mde of the main bound against n, one line per scenario. Middle: months needed against the
    improvement, same scenarios. Right: months needed by method in the drifting-payoff scenario.
    `labels` names the scenarios (SCENARIOS for the notes, REPORT_SCENARIOS for the final report)."""
    from report_figures import INK, MUTED, STYLE, WIDTH, _axes, _pyplot
    plt = _pyplot()
    names = list(SCENARIOS)
    shades = ['#9ec5f4', '#3987e5', '#0d366b', '#7b4fc9', '#9bd3b9', '#1baf7a', '#0b5c3d']
    dashes = ['-', '-', '-', '-.', '--', '--', '--']
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6))
    grid_d = np.round(np.arange(0.05, 1.0001, 0.025), 3)
    months = months_needed(table, grid_d)
    for name, colour, dash in zip(names, shades, dashes):
        line = table[(table.scenario == name) & (table.method == 'ewc_df8')].sort_values('n')
        ratio = line.ratio.iloc[-1]
        label = f'{labels[name]} ({ratio:.1f})'
        axes[0].plot(line.n, line.mde_sd, color=colour, ls=dash, marker='o', ms=2.5, lw=1.3, label=label)
        m = months[(months.scenario == name) & (months.method == 'ewc_df8')]
        axes[1].plot(m.effect_sd, m.months, color=colour, ls=dash, lw=1.3)
    focus = 'L2 signal_1'
    for method, key in [('oracle', 'oracle'), ('ewc_df8', 'ewc'), ('self_norm', 'sn'), ('hac_andrews', 'andrews'),
                        ('naive', 'naive')]:
        m = months[(months.scenario == focus) & (months.method == method)]
        label, colour, _ = STYLE[key]
        axes[2].plot(m.effect_sd, m.months, color=colour, lw=1.8 if key == 'ewc' else 1.2,
                     ls=':' if key == 'oracle' else '-', label=label)
    axes[0].set_xscale('log')
    axes[0].set_xticks([12, 24, 60, 180, 360], ['12', '24', '60', '180', '360'])
    axes[0].minorticks_off()
    axes[0].set_xlabel('measured months $n$ (log scale)')
    axes[0].set_ylabel('improvement / sd($Y_t$)')
    axes[0].set_title('Smallest gain bought 80% of the time', loc='left')
    for ax in axes[1:]:
        ax.set_yscale('log')
        ax.set_yticks([12, 24, 60, 120, 180, 360], ['12', '24', '60', '120', '180', '360'])
        ax.minorticks_off()
        ax.set_ylim(10, 400)
        ax.axhline(180, color=MUTED, lw=0.6, ls=':')
        ax.annotate('our 180 months', (1, 180), xycoords=('axes fraction', 'data'), xytext=(-2, 2),
                    textcoords='offset points', ha='right', va='bottom', fontsize=6, color=MUTED)
        ax.set_xlabel('true improvement / sd($Y_t$)')
    axes[1].set_ylabel('months for 80% power')
    axes[1].set_title('Months needed, EWC', loc='left')
    axes[2].set_title(f'Months needed by method, {labels[focus].split()[0]} $s$ = 1', loc='left')
    axes[2].legend(fontsize=5.8, loc='lower left')
    for ax in axes:
        _axes(ax)
    axes[0].set_ylim(0, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6.2,
               handlelength=2.4, title='scenario ($\\Omega/\\gamma_0$); left and middle panels: EWC $\\nu$ = 8',
               title_fontsize=6.2)
    fig.text(0.5, -0.24, 'Bought = one-sided 90% lower bound above 0. The naive and HAC bounds need fewer months only '
             'because they are too narrow: they also buy a worthless Z too often.', fontsize=6, color=INK, ha='center')
    fig.tight_layout(w_pad=1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--replot', action='store_true', help='redraw the figure from the saved table')
    args = parser.parse_args()
    out = RESULTS / 'power_mde.csv'
    if args.replot:
        table = pd.read_csv(out)
    else:
        table = mde_table()
        table.to_csv(out, index=False)
    months = months_needed(table)
    months.to_csv(RESULTS / 'power_months.csv', index=False)
    plot(table, ROOT / 'report' / 'figures' / 'final' / 'power.pdf')
    plot(table, ROOT / 'report' / 'figures' / 'report' / 'power.pdf', labels=REPORT_SCENARIOS)
    pd.set_option('display.width', 200)
    ewc = table[table.method == 'ewc_df8']
    print(ewc.pivot_table(index='scenario', columns='n', values='mde_sd', sort=False).round(2).to_string())
    print('\nPlug-in / simulated mde of EWC:')
    print((ewc.mde_plugin / ewc.mde).groupby(ewc.scenario, sort=False).describe()[['min', 'mean', 'max']].round(2))
    print('\nMonths needed for 80% power (EWC):')
    print(months[months.method == 'ewc_df8'].pivot_table(index='scenario', columns='effect_sd', values='months',
                                                          sort=False).round(0).to_string())
    print(f'\nSaved {out.relative_to(ROOT)}, power_months.csv and report/figures/final/power.pdf')


if __name__ == '__main__':
    main()
