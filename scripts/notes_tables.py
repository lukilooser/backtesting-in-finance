"""LaTeX tables of the simulation results, written from the saved results.

Run: pixi run python scripts/notes_tables.py [--only NAME ...]   (after the studies)
     -> report/tables/<name>.tex, one tabular each

The scorecard and level1 tables hold the numbers of Tables II and VI of the report.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
OUT = ROOT / 'report' / 'tables'
Y_ONLY = [('naive', 'naive'), ('hac_rule', 'HAC rule'), ('hac_andrews', 'HAC Andrews'), ('boot_rule', 'bootstrap'),
          ('self_norm', 'SN'), ('ewc_df8', 'EWC 8'), ('oracle', 'oracle')]
L1_LABELS = {'iid': 'i.i.d.', 'ar': 'AR 0.3', 'ar_tails': 'AR 0.3, $t_5$', 'full': 'AR 0.3, regimes, $t_5$',
             'strong_ar': 'AR 0.6, regimes, $t_5$'}
L15_LABELS = {'realistic': 'VAR features', 'persistent': 'persistent features', 'strong': 'strong signal',
              'strong_persistent': 'strong, persistent'}
L2_LABELS = {'iid_market': 'i.i.d. market', 'iid': 'default panel', 'signal_1': 'drifting payoff $s=1$',
             'signal_2': 'drifting payoff $s=2$'}


def _tabular(header, rows, align):
    lines = [f'\\begin{{tabular}}{{@{{}}{align}@{{}}}}', '\\toprule', ' & '.join(header) + ' \\\\', '\\midrule']
    lines += [' & '.join(row) + ' \\\\' if row != 'mid' else '\\midrule' for row in rows]
    lines += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines) + '\n'


def _pct(v):
    return '--' if pd.isna(v) else f'{100 * v:.1f}'


def _num(v, digits=2):
    return '--' if pd.isna(v) else f'{v:.{digits}f}'


def _write(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.tex').write_text(text, encoding='utf-8')
    print(f'Saved report/tables/{name}.tex')


def level1():
    table = pd.read_csv(RESULTS / 'coverage_level1.csv')
    cov = table.pivot_table(index=['design', 'n'], columns='method', values='coverage', sort=False)
    rows = []
    for design, label in L1_LABELS.items():
        for n in sorted(table.n.unique()):
            rows.append([label if n == table.n.min() else '', str(n)] + [_pct(cov.loc[(design, n), m]) for m, _ in Y_ONLY])
    _write('level1_coverage', _tabular(['design', '$n$'] + [lab for _, lab in Y_ONLY], rows, 'llrrrrrrr'))


def _coverage_margin(table, labels, name):
    """Coverage (%) and margin relative to the oracle, one row per design, for every Y_t-only method."""
    rows = []
    for design, label in labels.items():
        cell = table[table.design == design].set_index('method')
        oracle = cell.margin['oracle']
        rows.append([label] + [f'{_pct(cell.coverage[m])} ({_num(cell.margin[m] / oracle)})' for m, _ in Y_ONLY])
    _write(name, _tabular(['design'] + [lab for _, lab in Y_ONLY], rows, 'lrrrrrrr'))


def level15():
    _coverage_margin(pd.read_csv(RESULTS / 'coverage_level1_5.csv'), L15_LABELS, 'level15_coverage')


def level2():
    _coverage_margin(pd.read_csv(RESULTS / 'coverage_level2.csv'), L2_LABELS, 'level2_coverage')


def scorecard():
    """Table II: coverage and relative margin of each method, from methods_scorecard.csv."""
    card = pd.read_csv(RESULTS / 'methods_scorecard.csv')
    rows = [[r['method'], f"{r['L1 coverage min']:.1f}--{r['L1 coverage max']:.1f}",
             f"{r['L1 margin min']:.2f}--{r['L1 margin max']:.2f}", f"{r['L2 short coverage']:.1f}",
             f"{r['L2 short margin']:.2f}", f"{r['L2 long coverage min']:.1f}--{r['L2 long coverage max']:.1f}",
             f"{r['L2 long margin']:.2f}"] for r in card.to_dict('records')]
    header = ['method', 'L1 coverage', 'L1 margin', 'L2 short cov.', 'L2 short margin', 'L2 long coverage',
              'L2 long margin']
    _write('scorecard', _tabular(header, rows, 'lrrrrrr'))


def power():
    """Smallest gain detected 80% of the time by the EWC bound, and the months needed, per scenario."""
    table = pd.read_csv(RESULTS / 'power_mde.csv')
    months = pd.read_csv(RESULTS / 'power_months.csv')
    from power import SCENARIOS
    ewc = table[table.method == 'ewc_df8']
    grid = [12, 24, 60, 120, 180, 360]
    rows = []
    for name, label in SCENARIOS.items():
        cell = ewc[ewc.scenario == name].set_index('n')
        ratio = cell.ratio.iloc[-1]
        need = months[(months.scenario == name) & (months.method == 'ewc_df8')].set_index('effect_sd').months
        rows.append([label, _num(ratio, 1)] + [_num(cell.mde_sd.get(n, np.nan)) for n in grid]
                    + ['$>360$' if pd.isna(need[d]) else f'{need[d]:.0f}' for d in (0.1, 0.2, 0.3, 0.5)])
    header = ['scenario', '$\\Omega/\\gamma_0$'] + [f'$n={n}$' for n in grid] + ['0.1 sd', '0.2 sd', '0.3 sd', '0.5 sd']
    _write('power_ewc', _tabular(header, rows, 'lr' + 'r' * len(grid) + 'rrrr'))
    # Months needed for 0.2 sd by method, to show the price of honest bounds.
    methods = [('oracle', 'oracle'), ('ewc_df8', 'EWC 8'), ('self_norm', 'SN'), ('hac_andrews', 'HAC Andrews'),
               ('boot_rule', 'bootstrap'), ('naive', 'naive')]
    rows = []
    for name, label in SCENARIOS.items():
        cells = []
        for m, _ in methods:
            row = table[(table.scenario == name) & (table.method == m) & (table.n == 180)]
            need = months[(months.scenario == name) & (months.method == m) & (months.effect_sd == 0.2)].months
            cells.append(f'{_pct(row.coverage.iloc[0])} / ' + ('$>360$' if need.isna().all() else f'{need.iloc[0]:.0f}'))
        rows.append([label] + cells)
    _write('power_methods', _tabular(['scenario'] + [lab for _, lab in methods], rows, 'lrrrrrr'))


def preview_length():
    table = pd.read_csv(RESULTS / 'preview_length.csv')
    ewc = table[table.method == 'ewc_df8'].pivot_table(index='ratio', columns='n', values='coverage')
    rows = [[f'{ratio:g}'] + [_pct(ewc.loc[ratio, n]) for n in ewc.columns] for ratio in ewc.index]
    _write('preview_length', _tabular(['$\\Omega/\\gamma_0$'] + [str(n) for n in ewc.columns], rows,
                                      'l' + 'r' * len(ewc.columns)))


def levels():
    """False and correct buys at each one-sided level, from boundaries_level.csv."""
    table = pd.read_csv(RESULTS / 'boundaries_level.csv', keep_default_na=False, na_values=[''])
    rows = []
    for level in sorted(table.confidence.unique()):
        l1 = table[(table.level_name == 'Level 1') & (table.design == 'strong_ar') & (table.confidence == level)]
        l1 = l1.set_index('method')
        null = table[(table.level_name == 'Level 2') & (table.design == 'null') & (table.confidence == level)]
        drift = table[(table.level_name == 'Level 2') & (table.design == 'signal_1') & (table.confidence == level)]
        null, drift = null.set_index('method'), drift.set_index('method')
        mark = '\\textbf{' if abs(level - 0.90) < 1e-9 else '{'
        rows.append([f'{mark}{100 * level:g}\\%}}', f'{100 * (1 - level):g}',
                     _pct(l1.buy['ewc_df8']), _pct(l1.buy_at_02sd['ewc_df8']), _pct(l1.buy_at_02sd['oracle']),
                     _pct(1 - null.coverage['ewc_df8']), _pct(drift.buy['ewc_df8']), _pct(drift.buy['oracle'])])
    header = ['one-sided level', 'target', 'L1 false buys', 'L1 buys at 0.2 sd', 'oracle', 'L2 null: false buys',
              'L2 drift: buys', 'oracle']
    _write('levels', _tabular(header, rows, 'lrrrrrrr'))


def part4_level1():
    """Outside data on simulated series: coverage and margin relative to HAC of each method."""
    table = pd.read_csv(RESULTS / 'coverage_outside.csv')
    extra = pd.read_csv(RESULTS / 'coverage_outside_ewc.csv')
    table = pd.concat([table, extra[extra.method.isin(['ewc', 'ppi++_ewc'])]], ignore_index=True)
    table = table[(table.n == 180) & (table.m == 400)]
    methods = [('hac', 'HAC'), ('sn', 'SN'), ('ewc', 'EWC'), ('ppi++', 'PPI++'), ('ppi++_sn', 'SN PPI++'),
               ('ppi++_ewc', 'EWC PPI++')]
    rows = []
    for x_ar in (0.0, 0.9):
        for design in ('no_signal', 'linear_0.3', 'linear_0.6', 'quadratic_0.3', 'quadratic_0.6'):
            cell = table[(table.x_ar == x_ar) & (table.design == design)].set_index('method')
            hac = cell.margin['hac']
            rows.append([f'{x_ar:g}', design.replace('_', ' ')]
                        + [f'{_pct(cell.coverage[m])} ({_num(cell.margin[m] / hac)})' for m, _ in methods])
        rows.append('mid')
    _write('part4_level1', _tabular(['$X_t$ AR', 'design'] + [lab for _, lab in methods], rows[:-1], 'llrrrrrr'))


def part4_level2():
    """Outside data on simulated panels: coverage and margin relative to the oracle of each method."""
    rows = []
    for path, designs in (('level2_outside.csv', None), ('level2_impute.csv', None),
                          ('level2_impute_realistic.csv', None)):
        t = pd.read_csv(RESULTS / path)
        for design in designs or t.design.unique():
            cell = t[t.design == design].set_index('method')
            oracle = cell.margin['oracle']
            keep = [m for m in cell.index if m != 'oracle']
            rows.append([design.replace('_', ' '), ', '.join(f'{m.replace("_", " ")} {_pct(cell.coverage[m])} '
                                                            f'({_num(cell.margin[m] / oracle)})' for m in keep)])
    _write('part4_level2', _tabular(['design', 'coverage (margin / oracle) per method'], rows, 'lp{11cm}'))


TABLES = {'level1': level1, 'level15': level15, 'level2': level2, 'scorecard': scorecard, 'power': power,
          'preview_length': preview_length, 'levels': levels, 'part4_level1': part4_level1,
          'part4_level2': part4_level2}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--only', nargs='+', choices=sorted(TABLES), help='write only these tables')
    args = parser.parse_args()
    for name, make in TABLES.items():
        if args.only and name not in args.only:
            continue
        try:
            make()
        except FileNotFoundError as error:
            print(f'{name}: skipped ({error.filename} missing)')


if __name__ == '__main__':
    main()
