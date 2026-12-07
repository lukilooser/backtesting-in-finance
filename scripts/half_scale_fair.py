"""The tutors' [-0.5, 0.5] feature scale with the ridge penalty put back on the same footing (notes, Section
"Exploratory pipeline variants"). Fixed and committed BEFORE it is run.

Run: pixi run python scripts/half_scale_fair.py --dry-run   (synthetic panel, data/results/half_scale_fair_dry_run/)
     pixi run python scripts/half_scale_fair.py --real      (data/monthly, data/results/half_scale_fair/; once)

Why. The variant half_scale of scripts/ta_variants.py maps the ranks onto [-0.5, 0.5] instead of a unit
variance. Inside a month with N stocks the two scales differ by one factor,
    unit-variance feature = half-scale feature * k,   k = sqrt(12) (N - 1) / N,
and ridge with penalty alpha on features x / k fits exactly as ridge with penalty k^2 alpha on x (the
coefficients are k times larger, their penalty k^2 times). So half_scale also made every penalty of the
grid about 12 times stronger. This variant divides the grid by 12:
    half_scale_fair   feature_scale 'half' and alphas = Settings().alphas / 12
It is then the final run up to the factor ((N - 1) / N)^2, about 0.996 with 500 stocks, which is ignored. It
answers one question: does the [-0.5, 0.5] scale change anything once the penalty means the same thing?
The expected answer is no: its Y_t should be almost exactly the final run's.

Same pipeline as the other variants (final_run.final_run), the same reference check of Settings() against
the committed final run, the same guards (output folder must not exist, scripts/ without uncommitted
changes). It is one more exploratory variant: it never replaces the pre-registered conclusion. The script
also reports how close its Y_t is to the committed final run (largest gap and correlation).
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
from pipeline import load_data
from ta_variants import FINAL, RESULTS, check_reference, run_variant

ROOT = Path(__file__).resolve().parents[1]
FACTOR = 12.0     # k^2 with k = sqrt(12) (N - 1) / N, the ((N - 1) / N)^2 part ignored


def fair_settings(base=None):
    """Half-scale features with the penalty grid divided by FACTOR."""
    base = Settings() if base is None else base
    return replace(base, feature_scale='half', alphas=tuple(a / FACTOR for a in base.alphas))


def gap_to_reference(y_series, reference):
    """Largest absolute gap and correlation between a Y_t series and a reference one (same dates)."""
    out, ref = pd.read_csv(y_series), pd.read_csv(reference)
    if (out.yyyymm.to_numpy() != ref.yyyymm.to_numpy()).any():
        raise ValueError('the evaluation dates differ')
    return {'largest_gap_y': float(np.abs(out.y - ref.y).max()), 'corr_y': float(np.corrcoef(out.y, ref.y)[0, 1]),
            'mean_y': float(out.y.mean()), 'mean_y_reference': float(ref.y.mean())}


def half_scale_fair(panel, baseline, additional, base_settings, out_dir, source, reference=None):
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = fair_settings(base_settings)
    row = run_variant(panel, baseline, additional, settings, out_dir / 'half_scale_fair',
                      f'{source}, variant half_scale_fair', 1)
    table = pd.DataFrame([{'variant': 'half_scale_fair'} | row])
    table['bound_above_0'] = table.ewc_low > 0
    table.to_csv(out_dir / 'variants.csv', index=False)
    gap = (gap_to_reference(out_dir / 'half_scale_fair' / 'y_series.csv', reference)
           if reference is not None else None)
    commit, dirty = git_state()
    meta = {'source': source, 'settings': settings.to_dict(), 'factor': FACTOR, 'commit': commit,
            'uncommitted_scripts': dirty, 'gap_to_final_run': gap, 'seconds': round(time.time() - started, 1)}
    (out_dir / 'run.json').write_text(json.dumps(meta, indent=2, default=str))
    print(table[['variant', 'mean_y', 'ewc_low', 'self_norm_low', 'p_value', 'q0', 'q1', 'sharpe0', 'sharpe1',
                 'alpha0_at_max', 'alpha1_at_max']].round(5).to_string(index=False))
    print(f'Gap to the final run: {gap}')
    print(f'Saved in {out_dir}')
    return table, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='synthetic panel, data/results/half_scale_fair_dry_run/')
    mode.add_argument('--real', action='store_true', help='data/monthly, data/results/half_scale_fair/ (once)')
    args = parser.parse_args()
    settings = Settings()
    if args.real:
        out_dir = RESULTS / 'half_scale_fair'
        if out_dir.exists():
            raise SystemExit(f'{out_dir} exists: the variant has already been run')
        commit, dirty = git_state()
        if commit is None or dirty:
            raise SystemExit('the variant needs a git checkout without uncommitted changes in scripts/')
        panel, baseline, additional = load_data(ROOT / 'data' / 'monthly')
        check_reference(panel, baseline, additional)
        half_scale_fair(panel, baseline, additional, settings, out_dir, 'monthly', FINAL / 'y_series.csv')
    else:
        from final_run import dry_run_panel
        panel, baseline, additional = dry_run_panel(settings)
        half_scale_fair(panel, baseline, additional, settings, RESULTS / 'half_scale_fair_dry_run',
                        'synthetic (dry run)')


if __name__ == '__main__':
    main()
