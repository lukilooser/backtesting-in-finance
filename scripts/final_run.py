"""The single final run on real data, with every Part 0 choice fixed in config.Settings (notes, Table 1).

Run: pixi run python scripts/final_run.py --dry-run   (synthetic panel, writes data/results/final_dry_run/)
     pixi run python scripts/final_run.py --real      (real data/monthly panel, writes data/results/final/;
                                                       once, on a clean checkout of main)

Part 0 point 18: the real run happens once. With --real the script refuses to start if
data/results/final/ already exists or if the git checkout has uncommitted changes in scripts/, and it
records the commit it ran from. Anything run afterwards is labelled robustness. The dry run goes through
exactly the same steps on a synthetic panel that starts `--outside` months before the preview.

Steps (all choices from Settings(), nothing tuned here):
  1. panel: months up to the end of the preview only (later months are never read into the analysis);
     Part 0 data rule (feature coverage over the preview, features only);
  2. Y_t on the n = 180 evaluation dates of the preview (pipeline.run);
  3. Part 0 intervals: main EWC interval, robustness intervals and the reading grid (decision.py), as
     one-sided 90% lower bounds (Part 0 as amended on 30 November);
     3b. diagnostics of points 19-20: dependence of Y_t and overlap of Z with B (diagnostics.py);
     3c. point 21: shorter previews ending at the same date, with reliability flags (preview_length.py);
     3d. point 22: power, the smallest improvement detected with probability 80% (also per preview length)
         and the measured months needed for improvements of 0.1 to 0.5 sd(Y_t) (preview_length.power_report);
  4. market states and earlier vs later halves (states.py), self-normalised and HAC (Andrews);
  5. influential dates: block deletion, block jackknife, extreme dates (sensitivity.py);
  6. Part 4 secondary analysis (point 16): f_t from Z imputed from B (impute_z), the network for the
     analysis and linear imputation as a check, on the outside dates (every month before the preview with
     both feature groups, impute_z needing one training window first) and on the preview; self-normalised
     PPI++ with lambda clipped to [0, 1]; plus the plain PPI++ interval with the HAC variance, for reference.
Outputs (in the output folder): y_series.csv, intervals.csv, conclusion.txt, dependence.csv, overlap.csv,
preview_lengths.csv, power.csv, states.csv, sensitivity.csv, sensitivity_summary.csv, extreme_dates.csv, sensitivity.pdf,
outside_predictor.csv, outside.csv, run.json.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from decision import MAIN, interval_report, read_grid
from diagnostics import dependence_report, overlap_report, overlap_summary
from impute_z import MLP, LinearImputer, imputed_predictor
from level2 import add_months
from outside_data import ppi_lambda, ppi_plus_ci
from pipeline import by_month, load_data, run, select_features
from preview_length import power_report, preview_table
from sensitivity import METHODS as SENSITIVITY_METHODS
from sensitivity import block_deletion, extreme_dates, plot, summary
from states import halves, market_volatility, state_means, volatility_states

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'data' / 'results'
BLOCK = 12          # dates per deleted block in the influential-date diagnostics (Part 0 point 15)


def git_state(root=ROOT):
    """(commit hash, True if tracked files under scripts/ have uncommitted changes); (None, None) without git."""
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True,
                                check=True).stdout.strip()
        changes = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no', '--', 'scripts'],
                                 cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(changes)


def up_to_preview_end(panel, settings):
    """The panel without the months after the preview: they play no part in the analysis."""
    return panel[panel.yyyymm <= settings.preview_end].reset_index(drop=True)


def outside_start(panel, baseline, additional, settings):
    """First month of the outside period (point 16): the earliest month m such that every month from m to
    the month before the preview is in the panel with at least one observed value in each feature group
    and one observed return. The preview start itself if the month before it does not qualify."""
    groups = panel.groupby('yyyymm')
    usable = (groups[baseline].count().sum(axis=1) > 0) & (groups[additional].count().sum(axis=1) > 0) \
        & (groups.target_ret_1m.count() > 0)
    usable = set(usable.index[usable.to_numpy()])
    start = settings.preview_start
    while add_months(start, -1) in usable:
        start = add_months(start, -1)
    return int(start)


def outside_analysis(panel, baseline, additional, y, settings):
    """Part 4 (point 16). Returns (table of intervals, the predictors on the timeline, details).

    The timeline is every month where f is defined (outside start + window to the end of the preview).
    The outside dates are those where f is defined and Y_t is not: from outside start + window to the
    month before the first evaluation date (so they include the first `window` preview months, as in the
    Level 2 studies); y is NaN there. The network and the linear imputation both fit B -> Z on the preview
    stock-months only; Y_t is never used to fit f, so no cross-fitting is needed.
    """
    imputers = {settings.outside_model: _imputer(settings.outside_model, settings),
                settings.outside_robustness: _imputer(settings.outside_robustness, settings)}
    predictors = {name: imputed_predictor(panel, baseline, additional, settings, model)
                  for name, model in imputers.items()}
    dates = predictors[settings.outside_model].index.to_numpy()
    timeline = pd.Series(np.nan, index=dates)
    timeline.loc[y.index] = y.to_numpy()
    if timeline.loc[y.index].isna().any() or len(timeline) <= len(y):
        raise ValueError('the outside predictor does not cover the preview, or there is no outside date')
    level = settings.two_sided_level   # its lower end is the Part 0 bound
    rows = []
    for name, f in predictors.items():
        f = f.reindex(dates).to_numpy()
        role = 'secondary' if name == settings.outside_model else 'robustness'
        lam = ppi_lambda(timeline.to_numpy(), f)
        corr = float(np.corrcoef(f[-len(y):], y.to_numpy())[0, 1])
        for variance, sn in [('self-normalised', True), ('HAC', False)]:
            ci = ppi_plus_ci(timeline.to_numpy(), f, level=level, self_normalised=sn)
            rows.append({'method': f'PPI++ ({variance}), f = {name} imputation',
                         'role': role if sn else 'reference', 'estimate': ci.estimate, 'low': ci.low,
                         'high': ci.high, 'width': ci.width, 'lam': lam, 'corr_f_y_preview': corr})
    table = pd.DataFrame(rows)
    frame = pd.DataFrame({'yyyymm': dates, 'y': timeline.to_numpy()}
                         | {f'f_{name}': f.reindex(dates).to_numpy() for name, f in predictors.items()})
    details = {'n': len(y), 'm': int(len(timeline) - len(y)), 'first_outside_date': int(dates[0])}
    return table, frame, details


def _imputer(name, settings):
    if name == 'mlp':
        return MLP(hidden=settings.outside_hidden, seed=settings.outside_seed)
    if name == 'linear':
        return LinearImputer()
    raise ValueError(f'unknown imputation model {name!r}')


def final_run(panel, baseline, additional, settings, out_dir, source):
    """Every step of the module docstring on one panel; writes the outputs to out_dir and returns run.json."""
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel = up_to_preview_end(panel, settings)

    # 1. Part 0 data rule (features only).
    baseline, additional, dropped = select_features(panel, baseline, additional, settings)
    start = outside_start(panel, baseline, additional, settings)
    panel = panel[panel.yyyymm >= start].sort_values(['yyyymm', 'permno'], kind='stable').reset_index(drop=True)
    print(f'{source}: {len(panel):,} stock-months from {start} to {settings.preview_end}; '
          f'{len(baseline)} baseline and {len(additional)} additional features kept, {len(dropped)} dropped',
          flush=True)

    # 2. Y_t on the preview.
    out = run(by_month(panel, baseline, additional, settings), settings)
    out.to_csv(out_dir / 'y_series.csv', index=False)
    y = pd.Series(out.y.to_numpy(), index=out.yyyymm.to_numpy())

    # 3. Part 0 intervals and the reading grid.
    report = interval_report(y.to_numpy(), settings)
    conclusion = read_grid(report)
    report.to_csv(out_dir / 'intervals.csv', index=False)
    (out_dir / 'conclusion.txt').write_text(conclusion + '\n')

    # 3b. Part 0 diagnostics (points 19-20): dependence of Y_t and overlap of Z with B, with their rules.
    dependence = dependence_report(y.to_numpy(), settings)
    pd.Series(dependence).to_csv(out_dir / 'dependence.csv', header=['value'])
    overlap = overlap_report(panel, baseline, additional, settings)
    overlap.to_csv(out_dir / 'overlap.csv', index=False)
    overlap_reading = overlap_summary(overlap)

    # 3c. Part 0 point 21: shorter previews ending at the same date (the last n measured months of this
    # run), flagged reliable from the synthetic minimum months for the dependence estimated in 3b.
    previews = preview_table(y.to_numpy(), out.yyyymm.to_numpy(), settings, dependence['ratio_ewc'])
    previews.to_csv(out_dir / 'preview_lengths.csv', index=False)
    # 3d. Part 0 point 22: power. The smallest improvement the main bound detects with probability 80% (also
    # per preview length, in preview_lengths.csv) and the months needed for given improvements.
    power = power_report(y.to_numpy(), settings)
    pd.Series({k: v for k, v in power.items() if k != 'months_needed'} | {f'months for {k}': v for k, v in
              power['months_needed'].items()}).to_csv(out_dir / 'power.csv', header=['value'])

    # 4. Market states (threshold from the months before the preview) and halves of the preview.
    labels, threshold = volatility_states(market_volatility(panel), settings.preview_start)
    state = labels.reindex(out.yyyymm).to_numpy()
    if pd.isna(state).any():
        raise ValueError('some evaluation months have no trailing volatility')
    states = pd.concat([state_means(y.to_numpy(), values, order, method, k, settings.two_sided_level)
                        .assign(split=split, method=method)
                        for split, values, order in [('volatility', state, ('low', 'high')),
                                                     ('halves', halves(len(y)), ('earlier', 'later'))]
                        for method, k in [('self_norm', None), ('hac', 'andrews')]], ignore_index=True)
    states[['split', 'method', 'state', 'n_obs', 'estimate', 'low', 'high', 'width']].to_csv(
        out_dir / 'states.csv', index=False)

    # 5. Influential dates.
    dates = out.yyyymm.to_numpy()
    deletion = pd.concat([block_deletion(y.to_numpy(), BLOCK, method, settings.two_sided_level, dates).assign(method=method)
                          for method in SENSITIVITY_METHODS], ignore_index=True)
    deletion.to_csv(out_dir / 'sensitivity.csv', index=False)
    pd.Series(summary(y.to_numpy(), BLOCK, settings.two_sided_level)).to_csv(out_dir / 'sensitivity_summary.csv',
                                                                         header=['value'])
    extreme_dates(y.to_numpy(), dates).to_csv(out_dir / 'extreme_dates.csv', index=False)
    plot(y.to_numpy(), dates, deletion[deletion.method == 'ewc'], out_dir / 'sensitivity.pdf', BLOCK)

    # 6. Part 4 secondary analysis.
    outside, predictors, details = outside_analysis(panel, baseline, additional, y, settings)
    outside.to_csv(out_dir / 'outside.csv', index=False)
    predictors.to_csv(out_dir / 'outside_predictor.csv', index=False)

    commit, dirty = git_state()
    meta = {'source': source, 'settings': settings.to_dict(), 'commit': commit, 'uncommitted_scripts': dirty,
            'baseline': baseline, 'additional': additional, 'dropped_features': dropped,
            'outside_start': start, 'volatility_threshold': threshold, 'conclusion': conclusion,
            'dependence': dependence, 'overlap': overlap_reading,
            'preview_lengths': previews.to_dict(orient='records'), 'power': power,
            'outside': details, 'seconds': round(time.time() - started, 1)}
    (out_dir / 'run.json').write_text(json.dumps(meta, indent=2, default=_json_default))
    _print(report, conclusion, outside, details, settings, out_dir, dependence, overlap_reading, previews, power)
    return meta


def _json_default(value):
    """numpy scalars (e.g. the yyyymm of the preview table) as plain Python numbers in run.json."""
    return value.item() if isinstance(value, np.generic) else str(value)


def _print(report, conclusion, outside, details, settings, out_dir, dependence, overlap, previews, power):
    kind = 'one-sided lower bounds' if settings.sided == 'lower' else 'two-sided intervals'
    print(f'\n{settings.confidence:.0%} {kind} for theta* = E[Y_t], n = {details["n"]} preview dates '
          f'(Part 4 and diagnostics: two-sided {settings.two_sided_level:.0%})')
    for row in report.itertuples():
        print(f'  {row.method:16s} ({row.role:10s}) [{row.low:.5f}, {row.high:.5f}]  width {row.width:.5f}  {row.sign}')
    print(f'Conclusion (Part 0 grid, main interval {MAIN}): {conclusion}')
    print(f'Dependence (point 19): Omega/gamma_0 = {dependence["ratio_ewc"]:.2f} (EWC), '
          f'{dependence["ratio_hac_andrews"]:.2f} (HAC Andrews), lag-1 acf {dependence["acf_1"]:.2f}: '
          f'{dependence["regime"]}, {dependence["reading"]}')
    print(f'Overlap of Z with B (point 20): median multiple correlation {overlap["median_multiple_corr"]:.2f}, '
          f'max {overlap["max_multiple_corr"]:.2f}: {overlap["reading"]}')
    print('Shorter previews (point 21), same end date, one-sided bounds:')
    for row in previews.itertuples():
        status = 'reliable' if row.reliable else 'not reliable'
        print(f'  {row.measured_months:3d} measured months ({row.preview_years:4.1f}-year preview): EWC {row.ewc_low:.5f}, '
              f'self-normalised {row.self_norm_low:.5f}: {row.decision} ({status}); '
              f'detects {row.mde80:.5f} ({row.mde80_sd:.2f} sd) 80% of the time')
    needed = ', '.join(f'{k}: {v:.0f}' for k, v in power['months_needed'].items())
    print(f'Power (point 22): with {power["n"]} months the main bound detects an improvement of {power["mde80"]:.5f} '
          f'({power["mde80_sd"]:.2f} sd(Y_t)) with probability 80%; measured months needed for 80% power: {needed}')
    print(f'\nPart 4 (secondary), m = {details["m"]} outside dates from {details["first_outside_date"]}')
    for row in outside.itertuples():
        print(f'  {row.method:47s} ({row.role:10s}) [{row.low:.5f}, {row.high:.5f}]  width {row.width:.5f}  '
              f'lambda {row.lam:.2f}  corr(f, Y) {row.corr_f_y_preview:.2f}')
    print(f'\nSaved in {out_dir}')


def dry_run_panel(settings, outside=120, n_stocks=200, seed=0):
    """A synthetic panel with the real-data shape (45 baseline, 26 additional features, 30% of Z missing,
    Z linked to B) that starts `outside` months before the preview and ends with it."""
    from level2_impute_realistic import REALISTIC
    from synthetic import PanelParams, simulate_panel
    params = PanelParams(**{**REALISTIC, 'n_stocks': n_stocks}, corr_zb=0.3, corr_zb_nonlinear=0.5,
                         start=add_months(settings.preview_start, -outside), end=settings.preview_end)
    return simulate_panel(params, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='synthetic panel, data/results/final_dry_run/')
    mode.add_argument('--real', action='store_true', help='THE final run on data/monthly (once)')
    parser.add_argument('--outside', type=int, default=120, help='dry run: outside months before the preview')
    parser.add_argument('--stocks', type=int, default=200, help='dry run: number of stocks')
    args = parser.parse_args()
    settings = Settings()

    if args.real:
        out_dir = RESULTS / 'final'
        if out_dir.exists():
            raise SystemExit(f'{out_dir} exists: the final run has already been done (Part 0 point 18)')
        commit, dirty = git_state()
        if commit is None or dirty:
            raise SystemExit('the final run needs a git checkout without uncommitted changes in scripts/')
        panel, baseline, additional = load_data(ROOT / 'data' / 'monthly')
        final_run(panel, baseline, additional, settings, out_dir, 'monthly')
    else:
        panel, baseline, additional = dry_run_panel(settings, args.outside, args.stocks)
        final_run(panel, baseline, additional, settings, RESULTS / 'final_dry_run', 'synthetic (dry run)')


if __name__ == '__main__':
    main()
