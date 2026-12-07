"""Exploratory variants on real data that choose the ridge penalty from what the book uses instead of the
validation mean squared error (notes, Section "Tuning the ridge penalty on what the book uses"). Fixed and
committed BEFORE any of them is run.

Run: pixi run python scripts/tuning_variants.py --dry-run   (synthetic panel, data/results/tuning_variants_dry_run/)
     pixi run python scripts/tuning_variants.py --real      (data/monthly, data/results/tuning_variants/; once)

Why: the final run chooses the penalty with the smallest validation mean squared error, but the book only
uses the ranking of the predictions. Returns are mostly noise, so the squared error prefers a large penalty
(it hit the top of the grid in about half of the months); a very large penalty turns the ridge into the
sum of the single-feature signals (the X'y direction), which leans on the 17 momentum variants of the 42
Price features. In the sanity checks (scripts/sanity_checks.py) plain least squares beat the tuned ridge in
every period. Each variant changes only how the penalty is chosen:

  tune_book       penalty with the largest mean gross return of the validation months' books
  tune_rank_ic    penalty with the largest mean Spearman correlation between predictions and returns
  tune_book_wide  as tune_book, with penalties up to 1e4 (ta_variants.WIDE_ALPHAS, half-decade steps)
  ols             no tuning: least squares (a single penalty of 1e-8)

The validation months, the refit on the whole window, the book, the costs and the utility are those of the
final run (pipeline.fit, Settings()). Each variant goes through the whole final-run pipeline
(final_run.final_run) with Settings() changed only as listed, into its own folder <output>/<variant>/; the
penalty of the Part 4 surrogate run is chosen the same way. These variants are exploratory: they never
replace the pre-registered conclusion of data/results/final/, all of them are reported whatever they give,
and the family of four is corrected for multiple testing exactly as the feature splits and the tutors'
variants (feature_splits.one_sided_p_value and holm, family level 10%; Bonferroni bound at the one-sided
1 - 0.10 / 4 level). Z shows value under a variant only if Holm rejects for it. The Sharpe ratios of the two
books are reported for every variant, as a description of the model, without any test.

With --real the script first recomputes Y_t with Settings() and stops unless it matches the committed final
run (report/results/final/y_series.csv) to 1e-12 (ta_variants.check_reference), so the new option cannot
have changed the Part 0 pipeline. It stops too if its output folder exists or if scripts/ has uncommitted
changes, and records the commit.
"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
from config import Settings
from feature_splits import FAMILY_LEVEL, holm
from final_run import git_state
from pipeline import load_data
from ta_variants import WIDE_ALPHAS, check_reference, run_variant

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
OLS_ALPHA = 1e-8
VARIANTS = {
    'tune_book': {'tuning': 'book'},
    'tune_rank_ic': {'tuning': 'rank_ic'},
    'tune_book_wide': {'tuning': 'book', 'alphas': WIDE_ALPHAS},
    'ols': {'alphas': (OLS_ALPHA,)},
}


def settings_of(variant, base=None):
    """Settings of a variant: the final run's Settings() with the variant's changes."""
    return replace(Settings() if base is None else base, **VARIANTS[variant])


def penalties(out, settings):
    """Where the chosen penalties sit in the grid, for both books: share of months at the smallest and at
    the largest penalty, and the median penalty."""
    row = {}
    for j in (0, 1):
        alpha = out[f'alpha{j}']
        row |= {f'alpha{j}_at_min': float((alpha == min(settings.alphas)).mean()),
                f'alpha{j}_median': float(alpha.median())}
    return row


def tuning_variants(panel, baseline, additional, base_settings, out_dir, source):
    """Every variant on one panel, each in out_dir/<variant>/; writes out_dir/variants.csv and run.json."""
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, change in VARIANTS.items():
        settings = settings_of(name, base_settings)
        print(f'\n=== {name}: {change}', flush=True)
        row = run_variant(panel, baseline, additional, settings, out_dir / name, f'{source}, variant {name}',
                          len(VARIANTS))
        row |= penalties(pd.read_csv(out_dir / name / 'y_series.csv'), settings)
        rows.append({'variant': name} | row)
    table = pd.DataFrame(rows)
    table['holm_value'] = table.variant.map(holm(dict(zip(table.variant, table.p_value))))
    table['bound_above_0'] = table.ewc_low > 0
    table.to_csv(out_dir / 'variants.csv', index=False)
    commit, dirty = git_state()
    meta = {'source': source, 'base_settings': base_settings.to_dict(), 'commit': commit,
            'uncommitted_scripts': dirty, 'family_level': FAMILY_LEVEL,
            'variants': {k: {f: list(v) if isinstance(v, tuple) else v for f, v in change.items()}
                         for k, change in VARIANTS.items()},
            'seconds': round(time.time() - started, 1)}
    (out_dir / 'run.json').write_text(json.dumps(meta, indent=2, default=str))
    print('\nTuning variants (one-sided 90% EWC bounds; Holm at family level 10%):')
    print(table[['variant', 'mean_y', 'ewc_low', 'ewc_low_bonferroni', 'p_value', 'holm_value', 'q0', 'q1',
                 'sharpe0', 'sharpe1', 'alpha1_at_min', 'alpha1_at_max', 'part4_low']].round(5).to_string(index=False))
    print(f'Saved in {out_dir}')
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='synthetic panel, data/results/tuning_variants_dry_run/')
    mode.add_argument('--real', action='store_true', help='the four variants on data/monthly (once)')
    args = parser.parse_args()
    settings = Settings()
    if args.real:
        out_dir = RESULTS / 'tuning_variants'
        if out_dir.exists():
            raise SystemExit(f'{out_dir} exists: the tuning variants have already been run')
        commit, dirty = git_state()
        if commit is None or dirty:
            raise SystemExit('the variants need a git checkout without uncommitted changes in scripts/')
        panel, baseline, additional = load_data(ROOT / 'data' / 'monthly')
        check_reference(panel, baseline, additional)
        tuning_variants(panel, baseline, additional, settings, out_dir, 'monthly')
    else:
        from final_run import dry_run_panel
        panel, baseline, additional = dry_run_panel(settings)
        tuning_variants(panel, baseline, additional, settings, RESULTS / 'tuning_variants_dry_run',
                        'synthetic (dry run)')


if __name__ == '__main__':
    main()
