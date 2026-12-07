"""Equal-weighted top/bottom 10% book (notes, Section "Exploratory pipeline variants"). Fixed and committed
BEFORE it is run.

Run: pixi run python scripts/top_bottom_10.py --dry-run   (synthetic panel, data/results/top_bottom_10_dry_run/)
     pixi run python scripts/top_bottom_10.py --real      (data/monthly, data/results/top_bottom_10/; once)

Why. An analysis outside this repository (claude.ai artifact "Why the extra data did not help") found the
largest mean gain of Z with an equal-weighted book long the 10% highest and short the 10% lowest
predictions (about +0.05 to +0.09% per month in 1990-2004, 2005-2019 and 1990-2019, every 90% lower bound
below zero). That book was picked AFTER seeing the results of 18 constructions, so this run is exploratory
twice over: it never replaces the pre-registered conclusion, and its p-values must be read against the 18
tries (a Bonferroni bound at the one-sided 1 - 0.10 / 18 level is reported next to the 90% bound).

Two parts, both with the final run's kept feature lists (report/results/final/run.json):
  1. top_bottom_10 through the whole final-run pipeline (final_run.final_run, preview 2000-2019, evaluation
     2005-2019), Settings() with book 'top_bottom' and book_fraction 0.1; same reference check and guards
     as scripts/ta_variants.py.
  2. Long history: pipeline.run over formation months 1963-2019 (trading from 1968) for the rank book and
     the 10% book, and Y_t by period (1968-1999, 1990-2004, 2005-2019, 1990-2019) with the one-sided 90%
     EWC bound. The rank book must reproduce the books price_b and price_b_z of
     report/results/sanity/ladder_books.csv, and the 10% book over 2005-2019 must equal part 1 (from its
     second month: part 1 starts without a previous book, so its first month pays a full turnover).
"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from feature_splits import FAMILY_LEVEL, one_sided_p_value
from final_run import git_state
from inference import ewc_ci
from pipeline import by_month, load_data, run
from sanity_checks import HISTORY
from ta_variants import RESULTS, check_reference, run_variant

ROOT = Path(__file__).resolve().parents[1]
SANITY = ROOT / 'report' / 'results' / 'sanity'
VARIANT = {'book': 'top_bottom', 'book_fraction': 0.1}
TRIES = 18          # constructions x periods tried by the outside analysis before this book was picked
PERIODS = {'1968-1999': (196801, 199912), '1990-2004': (199001, 200412), '2005-2019': (200501, 201912),
           '1990-2019': (199001, 201912)}
BOOKS = ('rank', 'top_bottom_10')


def ten_settings(base=None):
    return replace(Settings() if base is None else base, **VARIANT)


def long_history(panel, baseline, additional, settings):
    """{book: monthly q0, q1, y, turnovers} over the whole history for the rank book and the 10% book."""
    panel = panel[panel.yyyymm <= settings.preview_end].sort_values(['yyyymm', 'permno'], kind='stable')
    months = by_month(panel.reset_index(drop=True), baseline, additional, settings)
    out = {}
    for book, s in zip(BOOKS, (settings, ten_settings(settings))):
        started = time.time()
        out[book] = run(months, s).set_index('yyyymm')[['q0', 'q1', 'y', 'turnover0', 'turnover1']]
        print(f'  long history, {book}: {len(out[book])} months, {time.time() - started:.0f} s', flush=True)
    return out


def _sharpe(q):
    return float(np.sqrt(12) * q.mean() / q.std(ddof=1))


def by_period(history, terms, periods=PERIODS, tries=TRIES):
    """Mean of Y_t, one-sided 90% EWC bound, Bonferroni bound over `tries`, p-value and book returns."""
    rows = []
    for book, s in history.items():
        for name, (lo, hi) in periods.items():
            part = s[(s.index >= lo) & (s.index <= hi)]
            y = part.y.to_numpy()
            if len(y) < 4 * terms:          # too few months for the EWC bound (dry run, short panels)
                continue
            rows.append({'book': book, 'period': name, 'months': len(y), 'mean_y': float(y.mean()),
                         'ewc_low': float(ewc_ci(y, df=terms, level=0.90, sided='lower').low),
                         'ewc_low_bonferroni': float(ewc_ci(y, df=terms, level=1 - FAMILY_LEVEL / tries,
                                                            sided='lower').low),
                         'p_value': one_sided_p_value(y, terms), 'q0': float(part.q0.mean()),
                         'q1': float(part.q1.mean()), 'sharpe0': _sharpe(part.q0), 'sharpe1': _sharpe(part.q1),
                         'turnover0': float(part.turnover0.mean()), 'turnover1': float(part.turnover1.mean())})
    return pd.DataFrame(rows)


def reference_gaps(history, ladder=None, official=None):
    """Largest gaps: rank book against the sanity ladder; 10% book over 2005-2019 against part 1."""
    gaps = {}
    if ladder is not None:
        rank = history['rank']
        ref = ladder.loc[rank.index]
        gaps['rank_vs_ladder'] = float(max(np.abs(rank.q0 - ref.price_b).max(), np.abs(rank.q1 - ref.price_b_z).max()))
    if official is not None:
        # From the second evaluation month: the first one has no previous book in part 1 (full turnover cost).
        later = official.iloc[1:]
        ten = history['top_bottom_10'].loc[later.yyyymm]
        gaps['ten_vs_official'] = float(np.abs(ten.y.to_numpy() - later.y.to_numpy()).max())
    return gaps


def top_bottom_10(panel, baseline, additional, base_settings, history_settings, out_dir, source, ladder=None):
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    row = run_variant(panel, baseline, additional, ten_settings(base_settings), out_dir / 'top_bottom_10',
                      f'{source}, variant top_bottom_10', TRIES)
    table = pd.DataFrame([{'variant': 'top_bottom_10'} | row])
    table.to_csv(out_dir / 'variants.csv', index=False)
    kept = json.loads((out_dir / 'top_bottom_10' / 'run.json').read_text())
    print('Long history:', flush=True)
    history = long_history(panel, kept['baseline'], kept['additional'], history_settings)
    pd.concat(history, axis=1).to_csv(out_dir / 'long_history.csv')
    periods = by_period(history, base_settings.ewc_terms)
    periods.to_csv(out_dir / 'by_period.csv', index=False)
    official = pd.read_csv(out_dir / 'top_bottom_10' / 'y_series.csv')
    gaps = reference_gaps(history, ladder, official)
    commit, dirty = git_state()
    meta = {'source': source, 'variant': VARIANT, 'tries': TRIES, 'settings': ten_settings(base_settings).to_dict(),
            'history_settings': history_settings.to_dict(), 'commit': commit, 'uncommitted_scripts': dirty,
            'reference_gaps': gaps, 'seconds': round(time.time() - started, 1)}
    (out_dir / 'run.json').write_text(json.dumps(meta, indent=2, default=str))
    print(table[['variant', 'mean_y', 'ewc_low', 'ewc_low_bonferroni', 'p_value', 'q0', 'q1', 'sharpe0', 'sharpe1',
                 'turnover0', 'turnover1']].round(5).to_string(index=False))
    print(periods.round(5).to_string(index=False))
    print(f'Reference gaps: {gaps}')
    print(f'Saved in {out_dir}')
    return table, periods, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='synthetic panel, data/results/top_bottom_10_dry_run/')
    mode.add_argument('--real', action='store_true', help='data/monthly, data/results/top_bottom_10/ (once)')
    args = parser.parse_args()
    settings = Settings()
    if args.real:
        out_dir = RESULTS / 'top_bottom_10'
        if out_dir.exists():
            raise SystemExit(f'{out_dir} exists: the variant has already been run')
        commit, dirty = git_state()
        if commit is None or dirty:
            raise SystemExit('the variant needs a git checkout without uncommitted changes in scripts/')
        panel, baseline, additional = load_data(ROOT / 'data' / 'monthly')
        check_reference(panel, baseline, additional)
        ladder = pd.read_csv(SANITY / 'ladder_books.csv', index_col=0)
        top_bottom_10(panel, baseline, additional, settings, replace(settings, **HISTORY), out_dir, 'monthly',
                      ladder)
    else:
        from final_run import dry_run_panel
        panel, baseline, additional = dry_run_panel(settings, outside=60)
        history = replace(settings, preview_start=int(panel.yyyymm.min()))
        top_bottom_10(panel, baseline, additional, settings, history, RESULTS / 'top_bottom_10_dry_run',
                      'synthetic (dry run)')


if __name__ == '__main__':
    main()
