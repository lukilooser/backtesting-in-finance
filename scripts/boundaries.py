"""Boundary studies: synthetic sweeps that show where the interval methods and the Part 0 choices stop
working (report/notes.tex, Section "Research questions"). No real data.

Run: pixi run python scripts/boundaries.py STUDY [--reps R] [--workers W]
     -> data/results/boundaries_<study>.csv (+ .json); figures: pixi run python scripts/boundary_figures.py

  preview     S1, S4  Level 1: coverage, width and power against the number of evaluation months n
  dependence  S6      Levels 1 and 1.5: coverage against the dependence ratio Omega / gamma_0
  redundancy  S5      Level 1.5 (exact) and Level 2 (oracle theta*): the value of Z as it overlaps with B
  level       S3      Levels 1 and 2: false and correct buys at the 80, 90, 95 and 99% levels
  window      S2      Level 2: theta*, dependence and power against the training window, preview fixed
  stress      S7      Level 2: fat tails, missing Z, the real-data dimensions, higher costs

The first three take a minute or two; the last three run the pipeline on fresh panels (several minutes
each with one process per core). Every study scores the Part 0 intervals (EWC nu = 8, self-normalised,
HAC Andrews, block bootstrap, naive), the HAC rule and the interval with the true long-run variance.

The intervals are location-equivariant: adding c to a series moves every interval by c. So at Level 1,
where theta does not change the dependence, one simulation at theta = 0 gives the buy rate for every
theta: buy at theta iff (lower bound at 0) > -theta. That gives power curves and the smallest theta
detected with probability 80% (mde) without simulating each theta.
"""
import argparse
import json
from dataclasses import replace
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import pandas as pd
from config import Settings
from coverage import DESIGNS as L1_DESIGNS
from coverage import ROOT, methods
from inference import rule_block_length
from level2 import ORACLE_SEED, oracle_theta, pipeline_ys
from simulate_var import VARParams
from simulate_y import simulate_y
from synthetic import PanelParams

RESULTS = ROOT / 'data' / 'results'
N = 180                                   # evaluation months of the real preview
METHODS = ('naive', 'hac_rule', 'hac_andrews', 'boot_rule', 'self_norm', 'ewc_df8', 'oracle')
LEVELS = (0.80, 0.90, 0.95, 0.99)
POWER = 0.80                              # the mde is the theta bought with this probability
SAMPLE_SIZES = (36, 60, 90, 120, 180, 240, 360)
EFFECTS = tuple(np.round(np.arange(0, 0.5001, 0.025), 3))   # theta / sd(Y_t)
PREVIEW_DESIGNS = ('iid', 'full', 'strong_ar')
PHIS = (0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.9)
FEATURE_ARS = (0.5, 0.8, 0.9, 0.95, 0.97, 0.98)
CORRELATIONS = tuple(np.round(np.arange(0, 0.951, 0.05), 2))
L2_CORRELATIONS = (0.0, 0.3, 0.6, 0.9)
SIGNAL_SCALES = (1.0, 0.5, 0.25)          # strength of Z in the exact redundancy curves
WINDOWS = (24, 36, 60, 120)
# Level 1.5 with the two signals of each group of the synthetic panel, so that its exact theta can be set
# next to the pipeline's theta* in the redundancy study.
PANEL_LIKE = {'n_baseline': 2, 'n_additional': 2, 'baseline_loadings': (0.003, -0.002),
              'additional_loadings': (0.004, 0.003)}
WINDOW_DESIGNS = {
    'default': PanelParams(),                     # the default panel: theta* about 0.5 sd(Y_t)
    'weak': PanelParams(signal_scale=0.5),        # Z half as strong
    'drift': PanelParams(signal_vol=1.0),         # persistent payoff of Z (Level 2 'signal_1')
}
STRESS_DESIGNS = {
    'fat_tails': (PanelParams(tail_df=5.0), {}),
    'missing_z': (PanelParams(missing_additional=0.5), {}),
    'real_dims': (PanelParams(n_stocks=500, n_baseline=45, n_additional=26, missing_additional=0.3), {}),
    'costs_30bp': (PanelParams(), {'cost_bps': 30.0}),
}


# ---------------------------------------------------------------------------------------------- scoring

def compared(omega, n):
    """{name: interval function} for METHODS; 'oracle' uses the long-run variance omega."""
    every = methods(SimpleNamespace(long_run_variance=omega), n, lags=(),
                    block_lengths=(rule_block_length(n),), ewc_dfs=(8,))
    return {name: every[name][1] for name in METHODS}


def bounds(y, omega, level=0.95):
    """{method: (low, high)}: the interval bounds of every series (row) of y."""
    return {name: np.array([f(series, level=level)[2:] for series in y]).T
            for name, f in compared(omega, y.shape[1]).items()}


def summarise(b, true_mean, **keys):
    """One row per method: coverage of true_mean, its Monte Carlo se, mean width, width relative to the
    oracle interval and the buy rate (lower bound above 0). `keys` are added as columns."""
    rows = []
    for name, (low, high) in b.items():
        rate = ((low <= true_mean) & (true_mean <= high)).mean()
        rows.append({**keys, 'method': name, 'coverage': rate, 'mc_se': np.sqrt(rate * (1 - rate) / len(low)),
                     'mean_width': (high - low).mean(), 'buy': (low > 0).mean()})
    table = pd.DataFrame(rows)
    table['width_rel'] = table.mean_width / table.loc[table.method == 'oracle', 'mean_width'].iloc[0]
    return table


def buy_rate(low, theta):
    """Buy rate at a true mean theta, from the lower bounds of series simulated at theta = 0."""
    return (np.asarray(low) > -theta).mean()


def mde(low, power=POWER):
    """Smallest theta bought with probability `power`, from lower bounds simulated at theta = 0."""
    return -np.quantile(low, 1 - power)


def expected_power(theta, omega, n, level=0.95):
    """Buy rate of a calibrated normal interval: P(Y_bar - z se > 0) with se = sqrt(omega / n)."""
    z = NormalDist().inv_cdf((1 + level) / 2)
    return NormalDist().cdf(theta / np.sqrt(omega / n) - z)


def _level2_series(params, settings, n_rep, workers, seed=0):
    """Pipeline Y_t on n_rep fresh panels, the oracle theta*, and Omega = n Var(Y_bar) across panels."""
    oracle = oracle_theta(params, settings, workers=workers)
    ys = pipeline_ys(params, settings, range(seed, seed + n_rep), workers)
    omega = ys.shape[1] * ys.mean(axis=1).var(ddof=1)
    return ys, oracle, omega


def _dependence(ys, omega):
    """Omega over the average within-series variance: the dependence ratio of the Level 2 series."""
    return omega / ys.var(axis=1, ddof=1).mean()


# ---------------------------------------------------------------------------------------------- studies

def preview_study(n_rep=2000, seed=0):
    """S1 and S4. Returns (coverage table, power table). Level 1 with theta = 0; sigma = sd(Y_t)."""
    tables, power = [], []
    for design in PREVIEW_DESIGNS:
        p = replace(L1_DESIGNS[design], theta=0.0)
        for n in SAMPLE_SIZES:
            b = bounds(simulate_y(p, n, n_rep, seed), p.long_run_variance)
            table = summarise(b, 0.0, design=design, n=n, omega_ratio=p.long_run_variance / p.sigma ** 2)
            table['mde'] = [mde(b[m][0]) / p.sigma for m in table.method]
            tables.append(table)
            power += [{'design': design, 'n': n, 'method': m, 'effect': d, 'power': buy_rate(b[m][0], d * p.sigma)}
                      for m in METHODS for d in EFFECTS]
    return pd.concat(tables, ignore_index=True), pd.DataFrame(power)


def dependence_study(n_rep=2000, seed=0):
    """S6. Coverage against the exact Omega / gamma_0: Level 1 (AR coefficient phi, with regimes and
    t_5 shocks) and Level 1.5 (feature persistence, strong signal)."""
    from simulate_var import simulate_var_y
    tables = []
    for phi in PHIS:
        p = replace(L1_DESIGNS['full'], phi=phi, theta=0.0)
        b = bounds(simulate_y(p, N, n_rep, seed), p.long_run_variance)
        tables.append(summarise(b, 0.0, level_name='Level 1', knob=phi,
                                omega_ratio=p.long_run_variance / p.sigma ** 2))
    for ar in FEATURE_ARS:
        p = VARParams(signal_scale=10.0, feature_ar=ar)
        b = bounds(simulate_var_y(p, N, n_rep, seed), p.long_run_variance)
        tables.append(summarise(b, p.theta, level_name='Level 1.5', knob=ar,
                                omega_ratio=p.long_run_variance / p.autocovariance(0)))
    return pd.concat(tables, ignore_index=True)


def redundancy_study(workers=None, l2_correlations=L2_CORRELATIONS):
    """S5. Exact Level 1.5 theta against corr(z, b) for Z at full, half and a quarter of its strength,
    with the power a calibrated interval would have at n = 180, and the pipeline's oracle theta* at a few
    correlations (Level 2, full strength; its Omega comes from 40 panel means, so its power is rough)."""
    rows = []
    for scale in SIGNAL_SCALES:
        for c in CORRELATIONS:
            p = VARParams(**PANEL_LIKE, corr_zb=float(c), signal_scale=scale)
            rows.append({'level_name': 'Level 1.5', 'signal_scale': scale, 'corr_zb': c, 'theta': p.theta,
                         'se': 0.0, 'sd_y': np.sqrt(p.autocovariance(0)), 'omega': p.long_run_variance,
                         'power_n180': expected_power(p.theta, p.long_run_variance, N)})
    settings = Settings()
    for c in l2_correlations:
        o = oracle_theta(PanelParams(corr_zb=c), settings, workers=workers)
        rows.append({'level_name': 'Level 2', 'signal_scale': 1.0, 'corr_zb': c, 'theta': o['theta'], 'se': o['se'],
                     'sd_y': o['sd_y'], 'omega': o['omega'], 'power_n180': expected_power(o['theta'], o['omega'], N)})
    table = pd.DataFrame(rows)
    table['theta_rel'] = table.theta / table.groupby(['level_name', 'signal_scale']).theta.transform('first')
    return table


def level_study(n_rep=2000, l2_reps=500, workers=None, seed=0):
    """S3. Buy rates at every confidence level. Level 1 (theta = 0: every buy is false; theta = 0.2 sd:
    every buy is correct), the saved Level 2 series of coverage_level2.py, and a Level 2 null design
    where Z is worthless (signal_scale = 0, theta* slightly below 0)."""
    tables = []
    for design in PREVIEW_DESIGNS:
        p = replace(L1_DESIGNS[design], theta=0.0)
        y = simulate_y(p, N, n_rep, seed)
        for level in LEVELS:
            b = bounds(y, p.long_run_variance, level)
            table = summarise(b, 0.0, level_name='Level 1', design=design, confidence=level, theta=0.0,
                              omega_ratio=p.long_run_variance / p.sigma ** 2)
            table['buy_at_02sd'] = [buy_rate(b[m][0], 0.2 * p.sigma) for m in table.method]
            tables.append(table)
    oracle = pd.read_csv(RESULTS / 'level2_oracle.csv').set_index('design').theta
    with np.load(RESULTS / 'level2_ys.npz') as saved:
        series = {name: (saved[name], oracle[name]) for name in saved.files}
    path = RESULTS / 'boundaries_null_ys.npz'
    if path.exists():
        with np.load(path) as saved:
            series['null'] = (saved['ys'], float(saved['theta']))
    else:
        ys, o, _ = _level2_series(PanelParams(signal_scale=0.0), Settings(), l2_reps, workers)
        np.savez_compressed(path, ys=ys, theta=o['theta'], theta_se=o['se'])
        series['null'] = (ys, o['theta'])
    for design, (ys, theta) in series.items():
        omega = ys.shape[1] * ys.mean(axis=1).var(ddof=1)
        for level in LEVELS:
            tables.append(summarise(bounds(ys, omega, level), theta, level_name='Level 2', design=design,
                                    confidence=level, theta=theta, omega_ratio=_dependence(ys, omega)))
    return pd.concat(tables, ignore_index=True)


def window_study(n_rep=300, workers=None):
    """S2. Preview fixed at 2000-2019, training window l in WINDOWS, so n = 240 - l evaluation months.
    For each design and l: theta*(l) (oracle), dependence and every method's coverage and buy rate."""
    tables = []
    for design, params in WINDOW_DESIGNS.items():
        for window in WINDOWS:
            settings = replace(Settings(), window=window)
            ys, o, omega = _level2_series(params, settings, n_rep, workers)
            tables.append(summarise(bounds(ys, omega), o['theta'], design=design, window=window, n=ys.shape[1],
                                    theta=o['theta'], theta_se=o['se'], sd_y=ys.std(),
                                    omega_ratio=_dependence(ys, omega)))
            print(f'  {design} l = {window}: theta* = {o["theta"]:.5f}', flush=True)
    return pd.concat(tables, ignore_index=True)


def stress_study(n_rep=300, workers=None):
    """S7. Each design changes one thing in the default panel (or settings); 'default' is the saved
    Level 2 series of coverage_level2.py ('iid', 500 panels)."""
    oracle = pd.read_csv(RESULTS / 'level2_oracle.csv').set_index('design').theta
    with np.load(RESULTS / 'level2_ys.npz') as saved:
        ys = saved['iid']
    omega = ys.shape[1] * ys.mean(axis=1).var(ddof=1)
    tables = [summarise(bounds(ys, omega), oracle['iid'], design='default', theta=oracle['iid'], sd_y=ys.std(),
                        omega_ratio=_dependence(ys, omega))]
    for design, (params, changes) in STRESS_DESIGNS.items():
        ys, o, omega = _level2_series(params, replace(Settings(), **changes), n_rep, workers)
        tables.append(summarise(bounds(ys, omega), o['theta'], design=design, theta=o['theta'], sd_y=ys.std(),
                                omega_ratio=_dependence(ys, omega)))
        print(f'  {design}: theta* = {o["theta"]:.5f}', flush=True)
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------------------------------------- main

STUDIES = ('preview', 'dependence', 'redundancy', 'level', 'window', 'stress')


def run(study, reps=None, workers=None):
    """Run one study and save its tables; returns the main table."""
    if study == 'preview':
        table, power = preview_study(reps or 2000)
        power.to_csv(RESULTS / 'boundaries_preview_power.csv', index=False)
    elif study == 'dependence':
        table = dependence_study(reps or 2000)
    elif study == 'redundancy':
        table = redundancy_study(workers)
    elif study == 'level':
        table = level_study(reps or 2000, workers=workers)
    elif study == 'window':
        table = window_study(reps or 300, workers)
    else:
        table = stress_study(reps or 300, workers)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f'boundaries_{study}.csv'
    table.to_csv(out, index=False)
    meta = {'study': study, 'reps': reps, 'methods': METHODS, 'settings': Settings().to_dict(),
            'oracle_seed': ORACLE_SEED}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2, default=str))
    print(f'Saved {out.relative_to(ROOT)}', flush=True)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('study', choices=STUDIES + ('all',))
    parser.add_argument('--reps', type=int, default=None, help='series (Level 1) or panels (Level 2) per cell')
    parser.add_argument('--workers', type=int, default=None)
    args = parser.parse_args()
    for study in STUDIES if args.study == 'all' else (args.study,):
        print(f'{study} ...', flush=True)
        run(study, args.reps, args.workers)


if __name__ == '__main__':
    main()
