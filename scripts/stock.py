"""The stock of simulated Y_t: simulate each scenario once, store it, analyse it from storage.

Run: pixi run python scripts/stock.py build [NAME ...] [--workers W] [--force]   (all scenarios by default)
     pixi run python scripts/stock.py list
     -> data/results/stock/<name>.npz (+ .json), one file per scenario
In code: s = load('L1 strong_ar');  s.first(60)  ->  the first 60 measured months of every series
         s.omega_at(60)                          ->  the long-run variance of those 60 months

Every study of the interval methods (coverage, width, buys, power, preview length) reads its series from
here, so they all score the same Y_t and any preview length is a cut of the same long series (tutors'
suggestion, 1 December 2026). A series stores N_MAX measured months (L2_N_MAX for the main Level 2
scenarios, whose pipeline is slow); the first n of them are a preview
with n measured months, since every simulator starts from its stationary law (Level 1: burn-in; Level
1.5: stationary start; Level 2: the pipeline on a panel that starts with the preview).

  Level 1    simulate_y: AR(1), volatility regimes, t_5 shocks; exact theta and Omega
  Level 1.5  simulate_var_y: the strategy on a VAR feature model (linear factor model); exact theta, Omega
  Level 2    the whole pipeline on fresh synthetic panels; theta* from level2.oracle_theta (long panels,
             other seeds) and Omega_n = n Var(Y_bar_n) across the stored series

Series of one scenario use the seeds 0, 1, ... (Level 2: one panel per seed), as in the earlier studies.
"""
import argparse
import json
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STOCK = ROOT / 'data' / 'results' / 'stock'
N_MAX = 360          # measured months per Level 1 and 1.5 series: previews of 6 to 35 years
L2_N_MAX = 180       # measured months per main Level 2 series (our preview; the pipeline is slow)
L1_REPS = 2000       # series per Level 1 and 1.5 scenario
L2_REPS = {'iid_market': 500, 'iid': 500, 'signal_1': 500, 'signal_2': 300, 'null': 300}   # panels (CPU time)
L2_SWEEP_REPS = 100  # panels per scenario of the window and stress sweeps
SWEEP_ORACLE_PANELS = 10   # long panels behind theta* of a sweep scenario (40 for the main ones)
# theta* already computed by `level2.py oracle` with the same settings and seeds (level2.ORACLE_SEED, 40 long
# panels of 1000 months): reused instead of computed again (identical by construction).
ORACLE_CACHE = ROOT / 'data' / 'results' / 'level2_oracle_cache.csv'
# Sweep scenarios identical to a main scenario: read from it instead of being simulated again.
ALIASES = {'L2 window default 60': 'L2 iid', 'L2 window drift 60': 'L2 signal_1', 'L2 stress default': 'L2 iid'}
PREVIEW_REPS = 20000  # series per design of the preview-length study (Part 0 point 21: a threshold near 90%)


@dataclass(frozen=True)
class Scenario:
    level: str                      # 'Level 1', 'Level 1.5' or 'Level 2'
    params: object                  # YParams, VARParams or PanelParams
    reps: int
    n_max: int = N_MAX
    changes: dict = field(default_factory=dict)   # Level 2: changes to the Part 0 settings
    note: str = ''
    oracle_panels: int = 40         # Level 2: long panels of 1000 months behind theta*


@cache
def scenarios():
    """{name: Scenario}, built on first use (the designs live in the study scripts, which import this one)."""
    from boundaries import FEATURE_ARS, PHIS, STRESS_DESIGNS, WINDOW_DESIGNS, WINDOWS
    from coverage import DESIGNS as L1
    from coverage_var import DESIGNS as L15
    from level2 import DESIGNS as L2
    from preview_length import DESIGNS as PREVIEW
    from simulate_var import VARParams
    from synthetic import PanelParams

    out = {f'L1 {name}': Scenario('Level 1', p, L1_REPS, note='coverage.DESIGNS') for name, p in L1.items()}
    for phi in sorted(set(PHIS) | {1 / 3}):
        out[f'L1 phi={phi:.2f}'] = Scenario('Level 1', replace(L1['full'], phi=phi), L1_REPS,
                                            note='full design with this AR coefficient')
    for ratio, p in PREVIEW.items():
        out[f'L1 preview R={ratio:g}'] = Scenario('Level 1', p, PREVIEW_REPS, 240,
                                                 note='point 21: coverage of the main bound near its threshold')
    out |= {f'L1.5 {name}': Scenario('Level 1.5', p, L1_REPS, note='coverage_var.DESIGNS') for name, p in L15.items()}
    for ar in FEATURE_ARS:
        out[f'L1.5 ar={ar:g}'] = Scenario('Level 1.5', VARParams(signal_scale=10.0, feature_ar=ar), L1_REPS,
                                          note='strong signal, this feature persistence')
    out |= {f'L2 {name}': Scenario('Level 2', p, L2_REPS[name], L2_N_MAX, note='level2.DESIGNS')
            for name, p in L2.items()}
    out['L2 null'] = Scenario('Level 2', PanelParams(signal_scale=0.0), L2_REPS['null'], L2_N_MAX, note='Z worthless')
    for name, p in WINDOW_DESIGNS.items():
        for window in WINDOWS:   # preview fixed at 2000-2019: 240 - window measured months
            if f'L2 window {name} {window}' in ALIASES:
                continue
            out[f'L2 window {name} {window}'] = Scenario('Level 2', p, L2_SWEEP_REPS, 240 - window,
                                                         {'window': window}, 'window sweep', SWEEP_ORACLE_PANELS)
    for name, (p, changes) in STRESS_DESIGNS.items():
        out[f'L2 stress {name}'] = Scenario('Level 2', p, L2_SWEEP_REPS, 180, dict(changes), 'stress design',
                                            SWEEP_ORACLE_PANELS)
    return out



@dataclass(frozen=True)
class Stock:
    """Stored series of one scenario: ys (reps, n_max), the true mean theta (Level 2: theta* and its
    Monte Carlo se), and the exact long-run variance and variance of Y_t (NaN at Level 2)."""
    name: str
    ys: np.ndarray
    theta: float
    theta_se: float = 0.0
    omega: float = float('nan')
    gamma_0: float = float('nan')

    @property
    def n_max(self):
        return self.ys.shape[1]

    @property
    def sd_y(self):
        """sd(Y_t): exact when known, else pooled across the stored series."""
        return float(np.sqrt(self.gamma_0)) if np.isfinite(self.gamma_0) else float(self.ys.std(axis=1, ddof=1).mean())

    def first(self, n):
        """The first n measured months of every series: previews with n measured months."""
        if not 1 <= n <= self.n_max:
            raise ValueError(f'{self.name}: n must be between 1 and {self.n_max}, got {n}')
        return self.ys[:, :n]

    def omega_at(self, n):
        """Long-run variance for previews of n months: exact when known, else n Var(Y_bar_n) across series."""
        if np.isfinite(self.omega):
            return float(self.omega)
        return float(n * self.first(n).mean(axis=1).var(ddof=1))

    def ratio_at(self, n):
        """Dependence Omega / gamma_0 at n months (Level 2: Omega_n over the mean within-series variance)."""
        if np.isfinite(self.omega) and np.isfinite(self.gamma_0):
            return float(self.omega / self.gamma_0)
        return self.omega_at(n) / float(self.first(n).var(axis=1, ddof=1).mean())


def simulate(scenario, workers=None, seed=0):
    """Simulate one scenario: dict with ys, theta, theta_se, omega, gamma_0."""
    p = scenario.params
    if scenario.level == 'Level 1':
        from simulate_y import simulate_y
        return {'ys': simulate_y(p, scenario.n_max, scenario.reps, seed), 'theta': p.theta, 'theta_se': 0.0,
                'omega': p.long_run_variance, 'gamma_0': p.sigma ** 2}
    if scenario.level == 'Level 1.5':
        from simulate_var import simulate_var_y
        return {'ys': simulate_var_y(p, scenario.n_max, scenario.reps, seed), 'theta': p.theta, 'theta_se': 0.0,
                'omega': p.long_run_variance, 'gamma_0': p.autocovariance(0)}
    from config import Settings
    from level2 import long_settings, oracle_theta, pipeline_ys
    settings = replace(Settings(), **scenario.changes)
    ys = pipeline_ys(p, long_settings(settings, scenario.n_max), range(seed, seed + scenario.reps), workers)
    cached = _cached_oracle(p, scenario)
    oracle = cached or oracle_theta(p, settings, n_panels=scenario.oracle_panels, workers=workers)
    return {'ys': ys, 'theta': oracle['theta'], 'theta_se': oracle['se'], 'omega': np.nan, 'gamma_0': np.nan}


def _cached_oracle(params, scenario):
    """theta* and its se from ORACLE_CACHE for a main Level 2 design with the Part 0 settings, else None."""
    if scenario.changes or scenario.oracle_panels != 40 or not ORACLE_CACHE.exists():
        return None
    import pandas as pd
    from level2 import DESIGNS
    names = [name for name, p in DESIGNS.items() if p == params]
    table = pd.read_csv(ORACLE_CACHE).set_index('design')
    if not names or names[0] not in table.index or table.n_panels[names[0]] != 40:
        return None
    return {'theta': float(table.theta[names[0]]), 'se': float(table.se[names[0]])}


def path_of(name):
    return STOCK / (ALIASES.get(name, name).replace(' ', '_').replace('=', '') + '.npz')


def build(names=None, workers=None, force=False):
    """Simulate and store every scenario in `names` (default: all) that is not stored yet."""
    STOCK.mkdir(parents=True, exist_ok=True)
    for name in names or scenarios():
        path = path_of(name)
        if path.exists() and not force:
            continue
        scenario = scenarios()[name]
        print(f'{name}: {scenario.reps} series of {scenario.n_max} months ...', flush=True)
        out = simulate(scenario, workers)
        np.savez_compressed(path, **out)
        meta = {'name': name, 'level': scenario.level, 'reps': scenario.reps, 'n_max': out['ys'].shape[1],
                'oracle_panels': scenario.oracle_panels if scenario.level == 'Level 2' else None,
                'changes': scenario.changes, 'note': scenario.note, 'theta': float(out['theta']),
                'params': scenario.params.to_dict()}
        path.with_suffix('.json').write_text(json.dumps(meta, indent=2, default=str))


def load(name):
    """The stored series of a scenario; raises with the build command if it is missing."""
    path = path_of(name)
    if not path.exists():
        raise SystemExit(f'{path} is missing: run `pixi run python scripts/stock.py build "{name}"`')
    with np.load(path) as saved:
        return Stock(name, saved['ys'], float(saved['theta']), float(saved['theta_se']), float(saved['omega']),
                     float(saved['gamma_0']))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('action', choices=['build', 'list'])
    parser.add_argument('names', nargs='*', help='scenarios (default: all)')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--force', action='store_true', help='simulate again even if stored')
    args = parser.parse_args()
    unknown = [n for n in args.names if n not in scenarios()]
    if unknown:
        raise SystemExit(f'unknown scenarios {unknown}; see `stock.py list`')
    if args.action == 'list':
        for name, s in scenarios().items():
            print(f'{name:28s} {s.level:9s} {s.reps:5d} x {s.n_max:3d}  {"stored" if path_of(name).exists() else "-"}')
        return
    build(args.names, args.workers, args.force)


if __name__ == '__main__':
    main()
