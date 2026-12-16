"""The [-0.5, 0.5] feature scale with the ridge penalty grid divided by 12. Exploratory.

Run: pixi run python scripts/half_scale_fair.py --dry-run   (synthetic panel)
     pixi run python scripts/half_scale_fair.py --real      (data/monthly, data/results/half_scale_fair/; once)

In a month of N stocks, the unit-variance feature is the half-scale feature times k = sqrt(12) (N - 1) / N,
and ridge with penalty alpha on x / k fits exactly like ridge with penalty k^2 alpha on x. So the variant
half_scale of ta_variants.py also made every penalty about 12 times stronger. Dividing the grid by 12 puts
the penalty back on the same footing; up to the factor ((N - 1) / N)^2 this is the final run again. The
script reports how close its Y_t is to the final run's.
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
    """Run the variant through the final-run pipeline into out_dir and compare its Y_t with `reference`."""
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
