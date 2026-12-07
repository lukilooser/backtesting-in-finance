"""Sanity checks of the data and of the model on real data, after the final run (notes, Section "Sanity
checks of the data and of the model"). Diagnostics of the pipeline only: no new claim about the value of Z.

Run: pixi run python scripts/sanity_checks.py --dry-run   (synthetic panel, data/results/sanity_dry_run/)
     pixi run python scripts/sanity_checks.py --real      (data/monthly, data/results/sanity/)

Question: the books of the final run lose money (annualised Sharpe ratio about -0.36 over 2005-2019) in
every variant. Is something wrong with the data or the model, or do the signals simply not work there?

  1. timing: the outcome of month t must be the stock's return of month t+1. The Chen-Zimmermann
     predictor STreversal is the return of the month itself, so target_ret_1m(t) must equal
     STreversal(t+1) wherever both are observed (STreversal is set to 0 when missing: those are skipped).
  2. single features without any model: rank-weighted long-short books sorted on each of eight classic
     signals, over 1968-1999, 2000-2004 and 2005-2019. Known signs before 2000: momentum positive,
     short-term reversal negative, size negative.
  3. a ladder of models through pipeline.run itself, over the whole history (formation months 1963-2019,
     so trading from 1968): one feature (Mom12m: with one feature the ridge book is exactly the book of a
     linear regression, sorted on the sign of its slope), the eight classic signals, the 42 Price
     features (B of the final run), B and Z (64, the final run), and B, Z and every other predictor with
     the Part 0 coverage over 2000-2019; and plain least squares (penalty 1e-8) on B and on B and Z.
     If the model works, its books should earn money before 2000, when the single signals did.
  4. leak test: a pure noise feature, then the noise plus the next-month return itself (an oracle). The
     pipeline must find nothing in the noise and a huge profit with the oracle, or it is broken.
The feature lists are those the final run kept (report/results/final/run.json); everything else is
Settings() (ridge grid, window 60, validation 12, rank book, 10 bp costs).
"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from final_run import git_state
from pipeline import by_month, feature_coverage, load_data, run

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
FINAL = ROOT / 'report' / 'results' / 'final'
CLASSIC = ['Mom12m', 'Size', 'STreversal', 'LRreversal', 'IdioVol3F', 'Beta', 'MaxRet', 'High52']
PERIODS = {'1968-1999': (196801, 199912), '2000-2004': (200001, 200412), '2005-2019': (200501, 201912),
           'whole': (0, 999999)}
HISTORY = {'preview_start': 196301, 'preview_end': 201912}   # formation months of the ladder
OLS_ALPHA = 1e-8


def timing_check(panel):
    """Share of stock-months where target_ret_1m(t) equals STreversal(t+1), and their correlation."""
    later = panel[['permno', 'yyyymm', 'STreversal']].copy()
    month = pd.PeriodIndex(later.yyyymm.astype(str), freq='M') - 1
    later['yyyymm'] = month.year * 100 + month.month
    both = panel[['permno', 'yyyymm', 'target_ret_1m']].merge(later, on=['permno', 'yyyymm'])
    both = both[both.target_ret_1m.notna() & both.STreversal.notna() & (both.STreversal != 0)]
    return {'pairs': len(both), 'share_equal': float(np.isclose(both.target_ret_1m, both.STreversal).mean()),
            'corr': float(np.corrcoef(both.target_ret_1m, both.STreversal)[0, 1]),
            'corr_same_month': float(panel[['target_ret_1m', 'STreversal']].corr().iloc[0, 1])}


def sorted_book(panel, feature):
    """Monthly return of the rank-weighted long-short book sorted on one feature (no model, no cost):
    long the high values, short the low ones; stocks without the feature or the outcome are left out."""
    d = panel[['yyyymm', feature, 'target_ret_1m']].dropna()
    ranks = d.groupby('yyyymm')[feature].rank(pct=True)
    count = d.groupby('yyyymm')[feature].transform('count')
    centred = ranks - 0.5 * (1 + 1 / count)
    weights = 2 * centred / centred.abs().groupby(d.yyyymm).transform('sum')
    return (weights * d.target_ret_1m).groupby(d.yyyymm).sum()


def summary(q, periods=PERIODS):
    """{period: mean, t-statistic, annualised Sharpe ratio, months} of a monthly return series."""
    out = {}
    for name, (lo, hi) in periods.items():
        s = q[(q.index >= lo) & (q.index <= hi)].dropna()
        sd = s.std(ddof=1)
        out[name] = {'mean': float(s.mean()), 't': float(s.mean() / sd * np.sqrt(len(s))),
                     'sharpe': float(np.sqrt(12) * s.mean() / sd), 'months': len(s)}
    return out


def single_features(panel, features=CLASSIC):
    rows = []
    for f in features:
        for period, values in summary(sorted_book(panel, f)).items():
            rows.append({'feature': f, 'period': period} | values)
    return pd.DataFrame(rows)


def ladder(panel, classic, baseline, additional, others, settings):
    """Runs of pipeline.run whose two books form the ladder: {run: (B features, extra features, settings)}."""
    ols = replace(settings, alphas=(OLS_ALPHA,))
    return {
        'classic': (classic[:1], classic[1:], settings, ('one_feature', 'classic')),
        'final': (baseline, additional, settings, ('price_b', 'price_b_z')),
        'all': (baseline + additional, others, settings, ('price_b_z_again', 'all_predictors')),
        'ols': (baseline, additional, ols, ('ols_price_b', 'ols_price_b_z')),
        'leak': (['noise'], ['oracle'], settings, ('noise', 'noise_oracle')),
    }


def run_ladder(panel, classic, baseline, additional, others, settings, seed=0):
    """Monthly net returns of every book of the ladder (one column per book) and the details of each run."""
    panel = panel[panel.yyyymm <= settings.preview_end].sort_values(['yyyymm', 'permno'], kind='stable')
    panel = panel.reset_index(drop=True)
    panel['noise'] = np.random.default_rng(seed).standard_normal(len(panel))
    panel['oracle'] = panel.target_ret_1m
    books, details = {}, {}
    for name, (b, z, s, labels) in ladder(panel, classic, baseline, additional, others, settings).items():
        started = time.time()
        out = run(by_month(panel, b, z, s), s).set_index('yyyymm')
        largest = max(s.alphas)
        for j, label in enumerate(labels):
            books[label] = out[f'q{j}']
            details[label] = {'run': name, 'n_features': len(b) if j == 0 else len(b) + len(z),
                              'turnover': float(out[f'turnover{j}'].mean()),
                              'alpha_at_max': float((out[f'alpha{j}'] == largest).mean()) if len(s.alphas) > 1
                              else float('nan')}
        print(f'  {name}: {len(out)} months, {time.time() - started:.0f} s', flush=True)
    return pd.DataFrame(books), details


def ladder_table(books, details):
    rows = []
    for label, q in books.items():
        for period, values in summary(q).items():
            rows.append({'book': label, 'period': period} | details[label] | values)
    return pd.DataFrame(rows)


def sanity_checks(panel, classic, baseline, additional, others, settings, out_dir, source):
    """Every check of the docstring; writes its outputs to out_dir and returns the meta dict."""
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timing = timing_check(panel) if 'STreversal' in panel else None
    single_features(panel, classic).to_csv(out_dir / 'single_features.csv', index=False)
    print('Ladder over the whole history:', flush=True)
    books, details = run_ladder(panel, classic, baseline, additional, others, settings)
    books.to_csv(out_dir / 'ladder_books.csv')
    table = ladder_table(books, details)
    table.to_csv(out_dir / 'ladder.csv', index=False)
    commit, dirty = git_state()
    meta = {'source': source, 'settings': settings.to_dict(), 'commit': commit, 'uncommitted_scripts': dirty,
            'timing': timing, 'classic': classic, 'baseline': baseline, 'additional': additional,
            'others': others, 'seconds': round(time.time() - started, 1)}
    (out_dir / 'run.json').write_text(json.dumps(meta, indent=2, default=str))
    print(f'\nTiming: {timing}')
    view = table[table.period.isin(['1968-1999', '2005-2019'])].pivot(index='book', columns='period',
                                                                         values=['mean', 'sharpe'])
    print('\nBooks of the ladder (mean net return per month, annualised Sharpe ratio):')
    print(view.reindex(list(books)).round(4).to_string())
    print(f'Saved in {out_dir}')
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='synthetic panel, data/results/sanity_dry_run/')
    mode.add_argument('--real', action='store_true', help='data/monthly, data/results/sanity/')
    args = parser.parse_args()
    if args.real:
        out_dir = RESULTS / 'sanity'
        if out_dir.exists():
            raise SystemExit(f'{out_dir} exists: the sanity checks have already been run')
        commit, dirty = git_state()
        if commit is None or dirty:
            raise SystemExit('the checks need a git checkout without uncommitted changes in scripts/')
        groups = json.loads((ROOT / 'data' / 'monthly' / 'feature_groups.json').read_text())
        final = json.loads((FINAL / 'run.json').read_text())
        panel, _, _ = load_data(ROOT / 'data' / 'monthly')
        extra = pd.read_parquet(ROOT / 'data' / 'monthly' / 'panel.parquet', columns=groups['unused'])
        panel[groups['unused']] = extra.astype(float).to_numpy()
        coverage = feature_coverage(panel, groups['unused'], Settings())
        others = [f for f in groups['unused'] if coverage[f] >= Settings().min_feature_coverage]
        settings = replace(Settings(), **HISTORY)
        sanity_checks(panel, CLASSIC, final['baseline'], final['additional'], others, settings, out_dir, 'monthly')
    else:
        from final_run import dry_run_panel
        settings = Settings()
        panel, baseline, additional = dry_run_panel(settings, outside=60, n_stocks=100)
        history = replace(settings, preview_start=int(panel.yyyymm.min()))
        sanity_checks(panel, baseline[:8], baseline, additional[:20], additional[20:], history,
                      RESULTS / 'sanity_dry_run', 'synthetic (dry run)')


if __name__ == '__main__':
    main()
