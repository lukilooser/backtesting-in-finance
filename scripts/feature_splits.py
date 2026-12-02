"""Exploratory feature splits on real data, suggested by the tutors after the final run (notes, Section
"Exploratory feature splits"). Fixed and committed BEFORE any of them is run.

Run: pixi run python scripts/feature_splits.py --dry-run   (synthetic panel, data/results/feature_splits_dry_run/)
     pixi run python scripts/feature_splits.py --real      (data/monthly, data/results/feature_splits/; once)

The final run (final_run.py) used B = every 'Price' predictor and Z = every 'Analyst' and 'Event'
predictor. These four other splits are exploratory: they never replace the pre-registered conclusion,
all four are reported whatever they give, and the family is corrected for multiple testing.

  analyst       B = Price (as in the final run)        Z = Analyst only
  event         B = Price                              Z = Event only
  small_b       B = CONSERVATIVE (8 classic signals)   Z = Analyst only
  small_b_all   B = CONSERVATIVE                       Z = Analyst and Event (as in the final run)

Each split goes through the whole final-run pipeline (final_run.final_run: the Part 0 coverage rule on its
features, Y_t on the preview 2000-2019, the one-sided 90% bounds and the reading grid, the diagnostics of
points 19-22, market states, influential dates and Part 4), with Settings() unchanged, into its own folder
<output>/<split>/. The official result in data/results/final/ is never touched.

Multiple testing (four splits, family level 10%): each split gets the one-sided EWC p-value of
H0: theta* <= 0 (t with nu = 8 degrees of freedom); Holm's step-down procedure says which splits show
value at family level 10%. The Bonferroni bound, the one-sided 97.5% EWC bound (0.10 / 4 = 2.5%), is
reported too. A split "shows value" only if Holm rejects its H0.

With --real the script stops if its output folder exists or if scripts/ has uncommitted changes, and it
records the commit, as final_run.py does.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from config import Settings
from final_run import final_run, git_state
from inference import ewc_ci, t_two_sided_probability
from pipeline import load_data

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
FAMILY_LEVEL = 0.10
# Eight classic price-based signals of the 'Price' group: size, price momentum, short- and long-term
# reversal, idiosyncratic volatility, market beta, lottery-like returns and the 52-week high.
CONSERVATIVE = ['Size', 'Mom12m', 'STreversal', 'LRreversal', 'IdioVol3F', 'Beta', 'MaxRet', 'High52']
SPLITS = {
    'analyst': ('price', ['Analyst']),
    'event': ('price', ['Event']),
    'small_b': ('conservative', ['Analyst']),
    'small_b_all': ('conservative', ['Analyst', 'Event']),
}


def resolve(split, baseline, additional_by_group, conservative=CONSERVATIVE):
    """(baseline, additional) feature lists of a split, before the Part 0 coverage rule."""
    base, groups = SPLITS[split]
    if base == 'price':
        chosen = list(baseline)
    else:
        missing = [c for c in conservative if c not in baseline]
        if missing:
            raise ValueError(f'conservative features not in the baseline group: {missing}')
        chosen = list(conservative)
    return chosen, [c for g in groups for c in additional_by_group[g]]


def one_sided_p_value(y, df):
    """p-value of H0: theta* <= 0 against theta* > 0 with the EWC statistic Y_bar / se, Student-t(df)."""
    ci = ewc_ci(y, df=df)
    t = ci.estimate / ci.se
    tail = (1 - t_two_sided_probability(abs(t), df)) / 2           # P(T > |t|)
    return float(tail if t >= 0 else 1 - tail)


def holm(p_values, level=FAMILY_LEVEL):
    """{name: True if Holm's step-down procedure rejects H0 at family level `level`}."""
    order = sorted(p_values, key=p_values.get)
    rejected, k = {}, len(order)
    still = True
    for i, name in enumerate(order):
        still = still and p_values[name] <= level / (k - i)
        rejected[name] = still
    return rejected


def run_split(panel, baseline, additional, settings, out_dir, source):
    """The whole final-run pipeline on one split (into out_dir), and its summary row."""
    meta = final_run(panel, baseline, additional, settings, out_dir, source)
    out = pd.read_csv(Path(out_dir) / 'y_series.csv')
    bounds = pd.read_csv(Path(out_dir) / 'intervals.csv').set_index('method').low
    outside = pd.read_csv(Path(out_dir) / 'outside.csv').set_index('role')
    y = out.y.to_numpy()
    bonferroni = ewc_ci(y, df=settings.ewc_terms, level=1 - FAMILY_LEVEL / len(SPLITS), sided='lower')
    largest = max(settings.alphas)
    row = {'n_baseline': len(meta['baseline']), 'n_additional': len(meta['additional']),
           'n_dropped': len(meta['dropped_features']), 'mean_y': float(y.mean()), 'ewc_low': float(bounds['EWC']),
           'self_norm_low': float(bounds['self-normalised']), 'ewc_low_bonferroni': float(bonferroni.low),
           'p_value': one_sided_p_value(y, settings.ewc_terms), 'ratio_ewc': float(meta['dependence']['ratio_ewc']),
           'part4_low': float(outside.low['secondary']), 'q0': float(out.q0.mean()), 'q1': float(out.q1.mean()),
           'alpha0_at_max': float((out.alpha0 == largest).mean()), 'alpha1_at_max': float((out.alpha1 == largest).mean()),
           'conclusion': meta['conclusion']}
    return row


def feature_splits(panel, baseline, additional_by_group, settings, out_dir, source, conservative=CONSERVATIVE):
    """Every split on one panel, each in out_dir/<split>/; writes out_dir/splits.csv and out_dir/run.json."""
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, features = [], {}
    for name in SPLITS:
        b, z = resolve(name, baseline, additional_by_group, conservative)
        features[name] = {'baseline': b, 'additional': z}
        row = run_split(panel, b, z, settings, out_dir / name, f'{source}, split {name}')
        rows.append({'split': name} | row)
    table = pd.DataFrame(rows)
    rejected = holm(dict(zip(table.split, table.p_value)))
    table['holm_value'] = table.split.map(rejected)
    table['bound_above_0'] = table.ewc_low > 0
    table.to_csv(out_dir / 'splits.csv', index=False)
    commit, dirty = git_state()
    meta = {'source': source, 'settings': settings.to_dict(), 'commit': commit, 'uncommitted_scripts': dirty,
            'family_level': FAMILY_LEVEL, 'splits': {k: list(v[1]) for k, v in SPLITS.items()},
            'conservative': conservative, 'features': features, 'seconds': round(time.time() - started, 1)}
    (out_dir / 'run.json').write_text(json.dumps(meta, indent=2, default=str))
    print('\nExploratory feature splits (one-sided 90% EWC bounds; Holm at family level 10%):')
    print(table[['split', 'n_baseline', 'n_additional', 'mean_y', 'ewc_low', 'ewc_low_bonferroni', 'p_value',
                 'holm_value', 'part4_low']].round(5).to_string(index=False))
    print(f'Saved in {out_dir}')
    return table


def dry_run_panel(settings, outside=120, n_stocks=200, seed=0):
    """The synthetic panel of final_run's dry run (real-data shape, `outside` months before the preview),
    with the synthetic features given the roles of the real groups: the first 18 additional features play
    'Analyst', the other 8 'Event', and the first 8 baseline features the conservative set."""
    from final_run import dry_run_panel as panel_of_final_run
    panel, baseline, additional = panel_of_final_run(settings, outside, n_stocks, seed)
    groups = {'Analyst': additional[:18], 'Event': additional[18:]}
    return panel, baseline, groups, baseline[:len(CONSERVATIVE)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='synthetic panel, data/results/feature_splits_dry_run/')
    mode.add_argument('--real', action='store_true', help='the four splits on data/monthly (once)')
    args = parser.parse_args()
    settings = Settings()
    if args.real:
        out_dir = RESULTS / 'feature_splits'
        if out_dir.exists():
            raise SystemExit(f'{out_dir} exists: the exploratory splits have already been run')
        commit, dirty = git_state()
        if commit is None or dirty:
            raise SystemExit('the splits need a git checkout without uncommitted changes in scripts/')
        groups = json.loads((ROOT / 'data' / 'monthly' / 'feature_groups.json').read_text())
        panel, baseline, _ = load_data(ROOT / 'data' / 'monthly')
        feature_splits(panel, baseline, groups['additional_by_group'], settings, out_dir, 'monthly')
    else:
        panel, baseline, groups, conservative = dry_run_panel(settings)
        feature_splits(panel, baseline, groups, settings, RESULTS / 'feature_splits_dry_run', 'synthetic (dry run)',
                       conservative)


if __name__ == '__main__':
    main()
