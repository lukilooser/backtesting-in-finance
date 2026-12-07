"""Does the rolling model bet on momentum in the wrong direction at the wrong time? A diagnostic of the
sanity checks (notes, Section "Sanity checks of the data and of the model"). No new claim about Z.

Run: pixi run python scripts/momentum_sign.py --dry-run   (synthetic panel, data/results/momentum_sign_dry_run/)
     pixi run python scripts/momentum_sign.py --real      (data/monthly, data/results/momentum_sign/)

Question: over 2005-2019 the rank-weighted book sorted on Mom12m without any model earns about 0 before
costs, but the pipeline's book with Mom12m as its only feature loses about 0.44% per month before costs.
With one feature the ridge book only depends on the sign of the fitted slope: a positive slope gives the
momentum book (long past winners, short past losers), a negative one the same book reversed. So the gap
comes from the sign the model picks on the last 60 months, month by month.

For every formation month 1963-2019 (trading from 1968), with Settings() otherwise (ridge grid, window 60,
validation 12, rank book, 10 bp costs), the script records:
  - the fitted slope on Mom12m and its penalty (one-feature model);
  - the gross return of the fixed momentum book (always long past winners) and of the model's book, and
    both net of costs;
  - for the model with the 42 Price features of the final run (B), the rank correlation between its
    prediction and Mom12m: how much of a momentum bet the B book is that month, and in which direction.
Reference check: the net books of the one-feature model and of B must reproduce the books one_feature and
price_b of report/results/sanity/ladder_books.csv.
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
from pipeline import by_month, fit, load_data, portfolio
from sanity_checks import HISTORY

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
FINAL = ROOT / 'report' / 'results' / 'final'
SANITY = ROOT / 'report' / 'results' / 'sanity'
FEATURE = 'Mom12m'
PERIODS = {'1968-1999': (196801, 199912), '2000-2004': (200001, 200412), '2005-2019': (200501, 201912),
           '2005-2019 without 2009': (200501, 201912), '2007': (200701, 200712), '2009': (200901, 200912),
           '2016': (201601, 201612)}


def _turnover(w, previous):
    return w.sub(previous, fill_value=0.0).abs().sum()


def sign_series(panel, baseline, settings, feature=FEATURE):
    """One row per trading month: slope and penalty of the one-feature model, gross and net returns of the
    fixed momentum book and of the model's book, net return of the B book and its rank correlation with
    the feature."""
    months = by_month(panel, baseline, [], settings)
    j = baseline.index(feature)
    for m in months.values():
        m['mom'] = m['x0'][:, [j]]
    calendar = sorted(m for m in months if settings.preview_start <= m <= settings.preview_end)
    if len(calendar) != settings.preview_months:
        raise ValueError('Missing months inside the window')
    cost = settings.cost_bps / 1e4
    previous = {'fixed': pd.Series(dtype=float), 'model': pd.Series(dtype=float), 'b': pd.Series(dtype=float)}
    rows = []
    for i in range(settings.window, len(calendar)):
        train = [months[m] for m in calendar[i - settings.window:i]]
        now = months[calendar[i]]
        realised = np.nan_to_num(now['ret'], nan=0.0)
        intercept, coef, alpha = fit(train, 'mom', settings)
        b_intercept, b_coef, _ = fit(train, 'x0', settings)
        b_prediction = b_intercept + now['x0'] @ b_coef
        weights = {'fixed': portfolio(now['mom'][:, 0], now['permno'], settings),
                   'model': portfolio(intercept + now['mom'] @ coef, now['permno'], settings),
                   'b': portfolio(b_prediction, now['permno'], settings)}
        row = {'yyyymm': calendar[i], 'slope': float(coef[0]), 'alpha': float(alpha)}
        for name, w in weights.items():
            gross = float(w.to_numpy() @ realised)
            turnover = float(_turnover(w, previous[name]))
            row |= {f'gross_{name}': gross, f'net_{name}': gross - cost * turnover, f'turnover_{name}': turnover}
            previous[name] = w
        ranks = pd.Series(b_prediction).rank().to_numpy()
        row['b_corr_feature'] = float(np.corrcoef(ranks, now['mom'][:, 0])[0, 1])
        rows.append(row)
    return pd.DataFrame(rows)


def summary(series, periods=PERIODS):
    """By period: share of months the model bets against momentum, mean returns (per month) of the fixed
    and model books, the fixed book's mean in the months the model is long and short momentum, and the
    mean rank correlation of the B book with momentum."""
    rows = []
    for name, (lo, hi) in periods.items():
        s = series[(series.yyyymm >= lo) & (series.yyyymm <= hi)]
        if 'without 2009' in name:
            s = s[s.yyyymm // 100 != 2009]
        long, short = s[s.slope > 0], s[s.slope < 0]
        rows.append({'period': name, 'months': len(s), 'share_against': float((s.slope < 0).mean()),
                     'gross_fixed': s.gross_fixed.mean(), 'gross_model': s.gross_model.mean(),
                     'net_fixed': s.net_fixed.mean(), 'net_model': s.net_model.mean(), 'net_b': s.net_b.mean(),
                     'fixed_when_long': long.gross_fixed.mean() if len(long) else np.nan,
                     'fixed_when_short': short.gross_fixed.mean() if len(short) else np.nan,
                     'b_corr_feature': s.b_corr_feature.mean()})
    return pd.DataFrame(rows)


def reference_gap(series, books):
    """Largest gap between the net books here and the committed sanity books one_feature and price_b."""
    ref = books.loc[series.yyyymm]
    return {'one_feature': float(np.max(np.abs(series.net_model.to_numpy() - ref.one_feature.to_numpy()))),
            'price_b': float(np.max(np.abs(series.net_b.to_numpy() - ref.price_b.to_numpy())))}


def momentum_sign(panel, baseline, settings, out_dir, source, feature=FEATURE, books=None):
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel = panel[panel.yyyymm <= settings.preview_end].sort_values(['yyyymm', 'permno'], kind='stable')
    series = sign_series(panel.reset_index(drop=True), baseline, settings, feature)
    series.to_csv(out_dir / 'months.csv', index=False)
    table = summary(series)
    table.to_csv(out_dir / 'summary.csv', index=False)
    gap = reference_gap(series, books) if books is not None else None
    commit, dirty = git_state()
    meta = {'source': source, 'feature': feature, 'settings': settings.to_dict(), 'baseline': baseline,
            'commit': commit, 'uncommitted_scripts': dirty, 'reference_gap': gap,
            'seconds': round(time.time() - started, 1)}
    (out_dir / 'run.json').write_text(json.dumps(meta, indent=2, default=str))
    print(f'Reference gap: {gap}')
    print(table.round(4).to_string(index=False))
    print(f'Saved in {out_dir}')
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='synthetic panel, data/results/momentum_sign_dry_run/')
    mode.add_argument('--real', action='store_true', help='data/monthly, data/results/momentum_sign/')
    args = parser.parse_args()
    if args.real:
        out_dir = RESULTS / 'momentum_sign'
        if out_dir.exists():
            raise SystemExit(f'{out_dir} exists: the check has already been run')
        commit, dirty = git_state()
        if commit is None or dirty:
            raise SystemExit('the check needs a git checkout without uncommitted changes in scripts/')
        baseline = json.loads((FINAL / 'run.json').read_text())['baseline']
        panel, _, _ = load_data(ROOT / 'data' / 'monthly')
        books = pd.read_csv(SANITY / 'ladder_books.csv', index_col=0)
        momentum_sign(panel, baseline, replace(Settings(), **HISTORY), out_dir, 'monthly', books=books)
    else:
        from final_run import dry_run_panel
        settings = Settings()
        panel, baseline, _ = dry_run_panel(settings, outside=60, n_stocks=100)
        history = replace(settings, preview_start=int(panel.yyyymm.min()))
        momentum_sign(panel, baseline, history, RESULTS / 'momentum_sign_dry_run', 'synthetic (dry run)',
                      feature=baseline[0])


if __name__ == '__main__':
    main()
