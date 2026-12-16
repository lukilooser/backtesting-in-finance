"""Exploratory pipeline variants on real data, run after the final run with every choice fixed beforehand.

Run: pixi run python scripts/ta_variants.py --dry-run   (synthetic panel, data/results/ta_variants_dry_run/)
     pixi run python scripts/ta_variants.py --real      (data/monthly, data/results/ta_variants/; once)

Each variant changes one choice of the final run:

  half_scale     features ranked onto [-0.5, 0.5] instead of unit variance
  raw_target     the ridge learns the raw return, not the return minus the month's mean
  top_bottom_20  equal weights: long the 20% highest predictions, short the 20% lowest
  exp_utility    utility -exp(-eta q) with eta = ETA, a more risk-averse investor than log(1 + q)
  wide_alphas    ridge penalties up to 1e4 instead of 1e2 (the penalty sat at the top of the grid in about
                 half the months of the final run)
  combined       all five together

Each variant goes through the whole final-run pipeline into its own folder. They never replace the
pre-registered conclusion, all of them are reported, and the family is corrected for multiple testing as
the feature splits (Holm at family level 10%, and the Bonferroni bound). Under the exponential utility the
table divides Y_t by eta so that it reads as a return (the sign and the p-value do not change).

With --real the script first checks that Settings() still reproduces the committed final run to 1e-12, so
the new options cannot have changed the pipeline. It also stops if its output folder exists or if scripts/
has uncommitted changes, and records the commit.
"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from feature_splits import FAMILY_LEVEL, holm, one_sided_p_value
from final_run import final_run, git_state, outside_start, up_to_preview_end
from inference import ewc_ci
from pipeline import by_month, load_data, run, select_features

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
FINAL = ROOT / 'report' / 'results' / 'final'
ETA = 5.0
WIDE_ALPHAS = tuple(np.logspace(-3, 4, 15))
CHANGES = {
    'half_scale': {'feature_scale': 'half'},
    'raw_target': {'target': 'raw'},
    'top_bottom_20': {'book': 'top_bottom', 'book_fraction': 0.2},
    'exp_utility': {'utility': 'exp', 'eta': ETA},
    'wide_alphas': {'alphas': WIDE_ALPHAS},
}
VARIANTS = CHANGES | {'combined': {k: v for change in CHANGES.values() for k, v in change.items()}}


def settings_of(variant, base=None):
    """Settings of a variant: the final run's Settings() with the variant's changes."""
    return replace(Settings() if base is None else base, **VARIANTS[variant])


def unit(settings):
    """Divisor that puts Y_t in return units: eta for the exponential utility, 1 for log."""
    return settings.eta if settings.utility == 'exp' else 1.0


def final_run_y(panel, baseline, additional, settings):
    """Y_t exactly as step 2 of final_run.final_run computes it (same panel, rule and order)."""
    panel = up_to_preview_end(panel, settings)
    baseline, additional, _ = select_features(panel, baseline, additional, settings)
    start = outside_start(panel, baseline, additional, settings)
    panel = panel[panel.yyyymm >= start].sort_values(['yyyymm', 'permno'], kind='stable').reset_index(drop=True)
    return run(by_month(panel, baseline, additional, settings), settings)


def check_reference(panel, baseline, additional, committed=FINAL / 'y_series.csv'):
    """Stop unless Settings() reproduces the committed Y_t of the final run (max absolute gap <= 1e-12)."""
    out = final_run_y(panel, baseline, additional, Settings())
    ref = pd.read_csv(committed)
    if len(out) != len(ref) or (out.yyyymm.to_numpy() != ref.yyyymm.to_numpy()).any():
        raise SystemExit('the evaluation dates differ from the committed final run')
    gap = float(np.abs(out[['q0', 'q1', 'y']].to_numpy() - ref[['q0', 'q1', 'y']].to_numpy()).max())
    if gap > 1e-12:
        raise SystemExit(f'Settings() no longer reproduces the final run (largest gap {gap:.2e})')
    print(f'Reference check: Settings() reproduces the committed final run (largest gap {gap:.1e})', flush=True)
    return gap


def run_variant(panel, baseline, additional, settings, out_dir, source, family_size):
    """The whole final-run pipeline under one variant (into out_dir), and its summary row (return units)."""
    meta = final_run(panel, baseline, additional, settings, out_dir, source)
    out = pd.read_csv(Path(out_dir) / 'y_series.csv')
    bounds = pd.read_csv(Path(out_dir) / 'intervals.csv').set_index('method').low
    outside = pd.read_csv(Path(out_dir) / 'outside.csv').set_index('role')
    y, scale = out.y.to_numpy(), unit(settings)
    bonferroni = ewc_ci(y, df=settings.ewc_terms, level=1 - FAMILY_LEVEL / family_size, sided='lower')
    largest = max(settings.alphas)
    return {'mean_y': float(y.mean()) / scale, 'ewc_low': float(bounds['EWC']) / scale,
            'self_norm_low': float(bounds['self-normalised']) / scale,
            'ewc_low_bonferroni': float(bonferroni.low) / scale,
            'p_value': one_sided_p_value(y, settings.ewc_terms), 'ratio_ewc': float(meta['dependence']['ratio_ewc']),
            'part4_low': float(outside.low['secondary']) / scale, 'share_y_positive': float((y > 0).mean()),
            'q0': float(out.q0.mean()), 'q1': float(out.q1.mean()),
            'sharpe0': _sharpe(out.q0), 'sharpe1': _sharpe(out.q1),
            'turnover0': float(out.turnover0.mean()), 'turnover1': float(out.turnover1.mean()),
            'alpha0_at_max': float((out.alpha0 == largest).mean()), 'alpha1_at_max': float((out.alpha1 == largest).mean()),
            'units_divided_by': scale, 'conclusion': meta['conclusion']}


def _sharpe(q):
    """Annualised Sharpe ratio of a monthly long-short return (already an excess return)."""
    return float(np.sqrt(12) * q.mean() / q.std(ddof=1))


def ta_variants(panel, baseline, additional, base_settings, out_dir, source):
    """Every variant on one panel, each in out_dir/<variant>/; writes out_dir/variants.csv and run.json."""
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in VARIANTS:
        settings = settings_of(name, base_settings)
        print(f'\n=== {name}: {VARIANTS[name]}', flush=True)
        row = run_variant(panel, baseline, additional, settings, out_dir / name, f'{source}, variant {name}',
                          len(VARIANTS))
        rows.append({'variant': name} | row)
    table = pd.DataFrame(rows)
    rejected = holm(dict(zip(table.variant, table.p_value)))
    table['holm_value'] = table.variant.map(rejected)
    table['bound_above_0'] = table.ewc_low > 0
    table.to_csv(out_dir / 'variants.csv', index=False)
    commit, dirty = git_state()
    meta = {'source': source, 'base_settings': base_settings.to_dict(), 'commit': commit,
            'uncommitted_scripts': dirty, 'family_level': FAMILY_LEVEL, 'eta': ETA,
            'variants': {k: {f: list(v) if isinstance(v, tuple) else v for f, v in change.items()}
                         for k, change in VARIANTS.items()},
            'seconds': round(time.time() - started, 1)}
    (out_dir / 'run.json').write_text(json.dumps(meta, indent=2, default=str))
    print('\nExploratory pipeline variants (one-sided 90% EWC bounds in return units; Holm at family level 10%):')
    print(table[['variant', 'mean_y', 'ewc_low', 'ewc_low_bonferroni', 'p_value', 'holm_value', 'q0', 'q1',
                 'sharpe0', 'sharpe1', 'part4_low']].round(5).to_string(index=False))
    print(f'Saved in {out_dir}')
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='synthetic panel, data/results/ta_variants_dry_run/')
    mode.add_argument('--real', action='store_true', help='the six variants on data/monthly (once)')
    args = parser.parse_args()
    settings = Settings()
    if args.real:
        out_dir = RESULTS / 'ta_variants'
        if out_dir.exists():
            raise SystemExit(f'{out_dir} exists: the exploratory variants have already been run')
        commit, dirty = git_state()
        if commit is None or dirty:
            raise SystemExit('the variants need a git checkout without uncommitted changes in scripts/')
        panel, baseline, additional = load_data(ROOT / 'data' / 'monthly')
        check_reference(panel, baseline, additional)
        ta_variants(panel, baseline, additional, settings, out_dir, 'monthly')
    else:
        from final_run import dry_run_panel
        panel, baseline, additional = dry_run_panel(settings)
        ta_variants(panel, baseline, additional, settings, RESULTS / 'ta_variants_dry_run', 'synthetic (dry run)')


if __name__ == '__main__':
    main()
