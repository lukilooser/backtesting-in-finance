"""Boundary studies: synthetic sweeps that show where the interval methods and the Part 0 choices stop
working (report/notes.tex, Section "Research questions"). No real data.

Run: pixi run python scripts/stock.py build                  (once: the stored series of every scenario)
     pixi run python scripts/boundaries.py STUDY [--workers W]
     -> data/results/boundaries_<study>.csv (+ .json); figures: pixi run python scripts/boundary_figures.py

  preview     S1, S4  Level 1: coverage, margin and power against the number of measured months n
  dependence  S6      Levels 1 and 1.5: coverage against the dependence ratio Omega / gamma_0
  redundancy  S5      Level 1.5 (exact) and Level 2 (oracle theta*): the value of Z as it overlaps with B
  level       S3      Levels 1 and 2: false and correct buys at one-sided 80, 90, 95, 97.5 and 99.5%
  window      S2      Level 2: theta*, dependence and power against the training window, preview fixed
  stress      S7      Level 2: fat tails, missing Z, the real-data dimensions, higher costs

Every study reads its series from the stock (scripts/stock.py: simulated once, then analysed) and
scores the Part 0 rule, the one-sided 90% lower bound (amended 30 November 2026), of the Part 0
intervals (EWC nu = 8, self-normalised, HAC Andrews, block bootstrap, naive), of the HAC rule and of the
bound with the true long-run variance. Only `redundancy` still runs the pipeline (four oracle theta*).

The bounds are location-equivariant: adding c to a series moves every bound by c. So one stored
series with true mean theta gives the buy rate for every true mean d: Z is bought at d iff
low - theta + d > 0. That gives power curves and the smallest improvement detected with probability 80%
(mde) without simulating each d.
"""
import argparse
import json
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import pandas as pd
from config import ONE_SIDED_LEVELS, Settings
from coverage import FINAL, POWER, ROOT, evaluate, methods
from inference import rule_block_length
from level2 import ORACLE_SEED, oracle_theta
from simulate_var import VARParams
from synthetic import PanelParams

RESULTS = ROOT / 'data' / 'results'
N = 180                                   # measured months of the real preview
METHODS = ('naive', 'hac_rule', 'hac_andrews', 'boot_rule', 'self_norm', 'ewc_df8', 'oracle')
LEVELS = ONE_SIDED_LEVELS                 # one-sided levels of the level study (Part 0: 0.90)
SAMPLE_SIZES = (12, 24, 36, 60, 90, 120, 180, 240, 360)   # measured months (previews of 6 to 35 years)
EFFECTS = tuple(np.round(np.arange(0, 0.5001, 0.025), 3))   # true improvement d / sd(Y_t)
PREVIEW_DESIGNS = ('iid', 'full', 'strong_ar')
PHIS = (0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.9)
FEATURE_ARS = (0.5, 0.8, 0.9, 0.95, 0.97, 0.98)
CORRELATIONS = tuple(np.round(np.arange(0, 0.951, 0.05), 2))
L2_CORRELATIONS = (0.0, 0.3, 0.6, 0.9)
SIGNAL_SCALES = (1.0, 0.5, 0.25)          # strength of Z in the exact redundancy curves
WINDOWS = (24, 60, 120)        # 36 dropped on 1 December (CPU time; between 24 and 60)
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


def bounds(y, omega, level=FINAL.confidence):
    """{method: (estimates, lower bounds)}: the one-sided `level` lower bound of every series (row) of y."""
    return {name: evaluate(f, y, level, 'lower')[:, [0, 2]].T for name, f in compared(omega, y.shape[1]).items()}


def summarise(b, true_mean, **keys):
    """One row per method: coverage of true_mean (lower bound at most true_mean), its Monte Carlo se, mean
    margin (estimate - lower bound), margin relative to the oracle bound, the buy rate (lower bound above
    0) and the mde. `keys` are added as columns."""
    rows = []
    for name, (estimate, low) in b.items():
        rate = (low <= true_mean).mean()
        rows.append({**keys, 'method': name, 'coverage': rate, 'mc_se': np.sqrt(rate * (1 - rate) / len(low)),
                     'margin': (estimate - low).mean(), 'buy': (low > 0).mean(), 'mde': mde(low, true_mean)})
    table = pd.DataFrame(rows)
    table['margin_rel'] = table.margin / table.loc[table.method == 'oracle', 'margin'].iloc[0]
    return table


def buy_rate(low, effect, theta=0.0):
    """Buy rate at a true mean `effect`, from the lower bounds of series whose true mean is theta."""
    return (np.asarray(low) - theta + effect > 0).mean()


def mde(low, theta=0.0, power=POWER):
    """Smallest true mean bought with probability `power`, from lower bounds of series with mean theta."""
    return float(np.quantile(theta - np.asarray(low), power))


def expected_power(theta, omega, n, level=FINAL.confidence):
    """Buy rate of a calibrated one-sided normal bound: P(Y_bar - z se > 0) with se = sqrt(omega / n)."""
    z = NormalDist().inv_cdf(level)
    return NormalDist().cdf(theta / np.sqrt(omega / n) - z)


def _dependence(ys, omega):
    """Omega over the average within-series variance: the dependence ratio of the Level 2 series."""
    return omega / ys.var(axis=1, ddof=1).mean()


def _stored(name, n=None):
    """(series, theta, theta_se, omega) of a stored scenario, cut to its first n months (default all)."""
    from stock import load
    s = load(name)
    n = n or s.n_max
    return s.first(n), s.theta, s.theta_se, s.omega_at(n)


# ---------------------------------------------------------------------------------------------- studies

def preview_study():
    """S1 and S4. Returns (coverage table, power table). Level 1, the first n months of the stored series;
    effects and mde in units of sigma = sd(Y_t)."""
    from stock import load
    tables, power = [], []
    for design in PREVIEW_DESIGNS:
        s = load(f'L1 {design}')
        for n in SAMPLE_SIZES:
            b = bounds(s.first(n), s.omega)
            table = summarise(b, s.theta, design=design, n=n, omega_ratio=s.omega / s.gamma_0)
            table['mde'] = table.mde / s.sd_y
            tables.append(table)
            power += [{'design': design, 'n': n, 'method': m, 'effect': d,
                       'power': buy_rate(b[m][1], d * s.sd_y, s.theta)} for m in METHODS for d in EFFECTS]
    return pd.concat(tables, ignore_index=True), pd.DataFrame(power)


def dependence_study():
    """S6. Coverage at n = 180 against the exact Omega / gamma_0: Level 1 (AR coefficient phi, with regimes
    and t_5 shocks) and Level 1.5 (feature persistence, strong signal)."""
    from stock import load
    tables = []
    for phi in PHIS:
        s = load(f'L1 phi={phi:.2f}')
        tables.append(summarise(bounds(s.first(N), s.omega), s.theta, level_name='Level 1', knob=phi,
                                omega_ratio=s.omega / s.gamma_0))
    for ar in FEATURE_ARS:
        s = load(f'L1.5 ar={ar:g}')
        tables.append(summarise(bounds(s.first(N), s.omega), s.theta, level_name='Level 1.5', knob=ar,
                                omega_ratio=s.omega / s.gamma_0))
    return pd.concat(tables, ignore_index=True)


def redundancy_study(workers=None, l2_correlations=L2_CORRELATIONS):
    """S5. Exact Level 1.5 theta against corr(z, b) for Z at full, half and a quarter of its strength,
    with the power a calibrated one-sided 90% bound would have at n = 180, and the pipeline's oracle
    theta* at a few correlations (Level 2, full strength; theta* and Omega from 10 long panels since
    1 December, for CPU time, so its power is rough)."""
    rows = []
    for scale in SIGNAL_SCALES:
        for c in CORRELATIONS:
            p = VARParams(**PANEL_LIKE, corr_zb=float(c), signal_scale=scale)
            rows.append({'level_name': 'Level 1.5', 'signal_scale': scale, 'corr_zb': c, 'theta': p.theta,
                         'se': 0.0, 'sd_y': np.sqrt(p.autocovariance(0)), 'omega': p.long_run_variance,
                         'power_n180': expected_power(p.theta, p.long_run_variance, N)})
    settings = Settings()
    for c in l2_correlations:
        o = oracle_theta(PanelParams(corr_zb=c), settings, n_panels=10, workers=workers)   # 40 before 1 Dec.
        rows.append({'level_name': 'Level 2', 'signal_scale': 1.0, 'corr_zb': c, 'theta': o['theta'], 'se': o['se'],
                     'sd_y': o['sd_y'], 'omega': o['omega'], 'power_n180': expected_power(o['theta'], o['omega'], N)})
    table = pd.DataFrame(rows)
    table['theta_rel'] = table.theta / table.groupby(['level_name', 'signal_scale']).theta.transform('first')
    return table


def level_study():
    """S3. Buy rates at every one-sided level, n = 180. Level 1 with the series shifted to theta = 0 (every
    buy is false) and 0.2 sd (every buy is correct), the stored Level 2 designs and a Level 2 null design
    where Z is worthless (signal_scale = 0, theta* slightly below 0)."""
    from stock import load
    tables = []
    for design in PREVIEW_DESIGNS:
        s = load(f'L1 {design}')
        y = s.first(N) - s.theta
        for level in LEVELS:
            b = bounds(y, s.omega, level)
            table = summarise(b, 0.0, level_name='Level 1', design=design, confidence=level, theta=0.0,
                              omega_ratio=s.omega / s.gamma_0)
            table['buy_at_02sd'] = [buy_rate(b[m][1], 0.2 * s.sd_y) for m in table.method]
            tables.append(table)
    for design in ('iid_market', 'iid', 'signal_1', 'signal_2', 'null'):
        ys, theta, _, omega = _stored(f'L2 {design}', N)
        for level in LEVELS:
            tables.append(summarise(bounds(ys, omega, level), theta, level_name='Level 2', design=design,
                                    confidence=level, theta=theta, omega_ratio=_dependence(ys, omega)))
    return pd.concat(tables, ignore_index=True)


def window_study():
    """S2. Preview fixed at 2000-2019, training window l in WINDOWS, so n = 240 - l measured months.
    For each design and l: theta*(l) (oracle), dependence and every method's coverage and buy rate."""
    tables = []
    for design in WINDOW_DESIGNS:
        for window in WINDOWS:
            ys, theta, theta_se, omega = _stored(f'L2 window {design} {window}')
            tables.append(summarise(bounds(ys, omega), theta, design=design, window=window, n=ys.shape[1],
                                    theta=theta, theta_se=theta_se, sd_y=ys.std(), omega_ratio=_dependence(ys, omega)))
    return pd.concat(tables, ignore_index=True)


def stress_study():
    """S7. Each design changes one thing in the default panel (or settings); 'default' is the stored
    default panel ('L2 iid', first 180 months)."""
    tables = []
    for design in ('default',) + tuple(STRESS_DESIGNS):
        name = 'L2 iid' if design == 'default' else f'L2 stress {design}'
        ys, theta, _, omega = _stored(name, N)
        tables.append(summarise(bounds(ys, omega), theta, design=design, theta=theta, sd_y=ys.std(),
                                omega_ratio=_dependence(ys, omega)))
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------------------------------------- main

STUDIES = ('preview', 'dependence', 'redundancy', 'level', 'window', 'stress')


def run(study, workers=None):
    """Run one study and save its tables; returns the main table."""
    if study == 'preview':
        table, power = preview_study()
        power.to_csv(RESULTS / 'boundaries_preview_power.csv', index=False)
    elif study == 'dependence':
        table = dependence_study()
    elif study == 'redundancy':
        table = redundancy_study(workers)
    elif study == 'level':
        table = level_study()
    elif study == 'window':
        table = window_study()
    else:
        table = stress_study()
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f'boundaries_{study}.csv'
    table.to_csv(out, index=False)
    meta = {'study': study, 'stock': True, 'level': FINAL.confidence, 'sided': FINAL.sided, 'methods': METHODS,
            'settings': Settings().to_dict(), 'oracle_seed': ORACLE_SEED}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2, default=str))
    print(f'Saved {out.relative_to(ROOT)}', flush=True)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('study', choices=STUDIES + ('all',))
    parser.add_argument('--workers', type=int, default=None)
    args = parser.parse_args()
    for study in STUDIES if args.study == 'all' else (args.study,):
        print(f'{study} ...', flush=True)
        run(study, args.workers)


if __name__ == '__main__':
    main()
