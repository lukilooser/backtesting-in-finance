"""Level 1.5 coverage study: every interval method on the strategy-generated Y_t of simulate_var, scored
against its exact theta at the Part 0 rule (one-sided 90% lower bound; notes, Section "Level 1.5").

Run: pixi run python scripts/coverage_var.py    (after `scripts/stock.py build`: the stored series
     'L1.5 <design>', first 180 months)          ->  data/results/coverage_level1_5.csv
"""
import argparse
import json

import numpy as np
import pandas as pd
from coverage import FINAL, ROOT, methods, rule_block_length, score, with_andrews_k
from simulate_var import VARParams, simulate_var_y

# The defaults are those of the synthetic panel (theta 0.005, sd(Y_t) 0.009, close to the pipeline's
# 0.004 and 0.01). Dependence in Y_t needs persistent features AND a strong signal: Omega / gamma_0 is
# 1.05, 1.19, 3.8 and 11.3 for the four designs (11.3 is the range of the Level 2 drift designs).
DESIGNS = {
    'realistic': VARParams(),
    'persistent': VARParams(feature_ar=0.97),
    'strong': VARParams(signal_scale=10.0),
    'strong_persistent': VARParams(signal_scale=10.0, feature_ar=0.97),
}
N = 180   # our real preview: 240 months minus the 60-month window


def coverage_var(params, n=N, n_rep=2000, seed=0, level=FINAL.confidence, bootstrap=True, y=None):
    """score() at the Part 0 rule on n_rep series of simulate_var_y (or on the given series y), with every
    method of coverage.methods() (the oracle uses the exact Omega) and, if `bootstrap`, the block
    bootstrap with the rule-of-thumb block length."""
    y = simulate_var_y(params, n, n_rep, seed) if y is None else y
    blocks = (rule_block_length(n),) if bootstrap else ()
    compared = methods(params, n, block_lengths=blocks)
    compared.pop(f'boot_L{rule_block_length(n)}', None)   # the same method as 'boot_rule'
    return with_andrews_k(score(y, params.theta, compared, level), y)


def main():
    from stock import load
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--reps', type=int, default=2000, help='replications per design (log score check)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-bootstrap', action='store_true', help='skip the (slower) block bootstrap')
    args = parser.parse_args()

    tables, summary = [], []
    for name, p in DESIGNS.items():
        y = load(f'L1.5 {name}').first(N)
        tables.append(coverage_var(p, N, bootstrap=not args.no_bootstrap, y=y).assign(design=name))
        # The log score on the same paths (same seed): how far it is from the exact mean-variance theta.
        log_y = simulate_var_y(p, N, args.reps, args.seed, utility='log')
        summary.append({'design': name, 'theta': p.theta, 'sd_y': np.sqrt(p.autocovariance(0)),
                        'omega_ratio': p.long_run_variance / p.autocovariance(0), 'theta_log_mc': log_y.mean(),
                        'theta_log_mc_se': log_y.mean(axis=1).std() / np.sqrt(args.reps)})
    results = pd.concat(tables, ignore_index=True)
    out = ROOT / 'data' / 'results' / 'coverage_level1_5.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(out.with_name('coverage_level1_5_designs.csv'), index=False)
    meta = {'stock': 'L1.5 <design>', 'n': N, 'level': FINAL.confidence, 'sided': FINAL.sided,
            'bootstrap': not args.no_bootstrap, 'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))

    print(summary.to_string(index=False, float_format=lambda v: f'{v:.5g}'))
    table = results.pivot_table(index='design', columns='method', values='coverage', sort=False)
    print((100 * table).round(1).T.to_string())
    print(f'Saved {out.relative_to(ROOT)} (Monte Carlo se of a 90% coverage with 2000 series: 0.67 points)')


if __name__ == '__main__':
    main()
