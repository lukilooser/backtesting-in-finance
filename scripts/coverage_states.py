"""Coverage of the state-conditional intervals of states.py, on series with a known theta(s).

Run: pixi run python scripts/coverage_states.py [--reps 2000] [--seed 0]
     -> data/results/coverage_states.csv (+ .json with the designs)
In code: coverage_states(XYParams(r2=0.3), n=180, n_rep=500)

Series come from simulate_xy (Part 4): Y_t = theta + c x_t + e_t with x_t a stationary AR(1) market state
with N(0, 1) mean_width, c = sigma sqrt(r2), and e_t the Level 1 noise (AR(1), regimes, t_5 shocks by default).
The state is S_t = 'high' if x_t > 0, a threshold fixed in advance (the median of x_t). Then
    theta(high) = theta + c E[x | x > 0] = theta + c sqrt(2 / pi),   theta(low) = theta - c sqrt(2 / pi),
and the difference is 2 c sqrt(2 / pi), zero when r2 = 0. Every method sees the same series.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from simulate_xy import XYParams, simulate_xy
from states import state_intervals

ROOT = Path(__file__).resolve().parents[1]
TWO_SIDED = Settings().two_sided_level   # Part 0: two-sided level (lower end = one-sided 90%)
LABELS = ('low', 'high')
DIFFERENCE = 'high - low'

DESIGNS = {
    'no_effect': XYParams(r2=0.0, x_ar=0.9),          # Z's value does not depend on the state: test size
    'effect': XYParams(r2=0.3, x_ar=0.9),             # it does, through a persistent state
    'effect_fast_state': XYParams(r2=0.3, x_ar=0.0),  # same effect, state redrawn every month
}
SAMPLE_SIZES = (50, 100, 180)
METHODS = {'hac_rule': ('hac', None), 'hac_andrews': ('hac', 'andrews'), 'self_norm': ('self_norm', None)}


def true_values(params):
    """{target: true value} for the two states and their difference (linear link: nonlinear = 0)."""
    if params.nonlinear:
        raise ValueError('true_values assumes a linear link (nonlinear = 0)')
    shift = params.sigma * np.sqrt(params.r2) * np.sqrt(2 / np.pi)
    return {'low': params.theta - shift, 'high': params.theta + shift, DIFFERENCE: 2 * shift}


def coverage_states(params, n, n_rep=2000, seed=0, level=TWO_SIDED):
    """One row per method and target: coverage, mean width, share of series where the target is not
    estimable (a state with fewer than 2 dates; counted as not covered), and the share of intervals
    excluding 0 (for the difference: how often a state effect is declared)."""
    y, x = simulate_xy(params, n=n, m=1, n_series=n_rep, seed=seed)
    y, state = y[:, 1:], np.where(x[:, 1:, 0] > 0, 'high', 'low')
    truth = true_values(params)
    rows = []
    for name, (method, k) in METHODS.items():
        results = [state_intervals(y[r], state[r], LABELS, method, k, level) for r in range(n_rep)]
        for target, value in truth.items():
            low, high = np.array([results[r][target][1][2:] for r in range(n_rep)]).T
            defined = np.isfinite(low)
            covered = defined & (low <= value) & (value <= high)
            rows.append({'method': name, 'target': target, 'truth': value, 'coverage': covered.mean(),
                         'mc_se': np.sqrt(covered.mean() * (1 - covered.mean()) / n_rep),
                         'mean_width': np.mean(high[defined] - low[defined]) if defined.any() else np.nan,
                         'undefined': 1 - defined.mean(),
                         'excludes_zero': (defined & ((low > 0) | (high < 0))).mean()})
    return pd.DataFrame(rows)


def run_study(designs=None, sample_sizes=SAMPLE_SIZES, n_rep=2000, seed=0):
    """coverage_states() for every design and n (same seed: common random numbers)."""
    designs = DESIGNS if designs is None else designs
    tables = [coverage_states(params, n, n_rep, seed).assign(design=name, n=n)
              for name, params in designs.items() for n in sample_sizes]
    columns = ['design', 'n', 'method', 'target', 'truth', 'coverage', 'mc_se', 'mean_width', 'undefined',
               'excludes_zero']
    return pd.concat(tables, ignore_index=True)[columns]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    results = run_study(n_rep=args.reps, seed=args.seed)
    out = ROOT / 'data' / 'results' / 'coverage_states.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    meta = {'reps': args.reps, 'seed': args.seed, 'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))

    for value in ('coverage', 'excludes_zero'):
        table = results.pivot_table(index=['design', 'n'], columns=['target', 'method'], values=value, sort=False)
        print(f'\n{value} (%)')
        print((100 * table).round(1).to_string())
    print(f'\nSaved {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
