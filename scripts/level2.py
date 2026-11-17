"""Level 2: the whole chain (synthetic panel -> pipeline -> Y_t -> interval) against an oracle theta*.

Run: pixi run python scripts/level2.py oracle [--panels 40] [--months 1000] [--workers N]
     -> data/results/level2_oracle.csv (+ .json with the designs and settings)
In code: ys = pipeline_ys(DESIGNS['signal_1'], Settings(), seeds=range(8))   # array (8, n)
         oracle_theta(DESIGNS['signal_1'], Settings())                       # theta*, its se, ...

theta* = E[Y_t] has no closed form: it depends on the panel, the window, the costs and the utility.
Y_t is stationary, so the average of Y_t over many very long panels converges to it ("oracle run").
The long panels use the same settings as the preview, with only preview_end moved further out.
Their seeds start at ORACLE_SEED, far from the seeds 0, 1, ... of the coverage replications.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from pipeline import by_month, run
from synthetic import PanelParams, simulate_panel

ROOT = Path(__file__).resolve().parents[1]
ORACLE_SEED = 1_000_000

# Panel designs (notes, Section "Level 2"). The panel's own start and end are ignored: each run
# simulates exactly the months its preview needs. signal_vol makes Y_t autocorrelated.
DESIGNS = {
    # Statement 2.2.2 benchmark: i.i.d. market months (features, regimes and market all independent
    # over time); only the overlapping training windows link the Y_t.
    'iid_market': PanelParams(feature_ar=0.0),
    'iid': PanelParams(),                      # persistent features, constant payoff of Z: Y_t nearly uncorrelated
    'signal_1': PanelParams(signal_vol=1.0),   # lag-1 autocorrelation of Y_t about 0.3, long memory
    'signal_2': PanelParams(signal_vol=2.0),   # about 0.6
}
# BLAS libraries start one thread per core in every process; with one process per core, a single
# thread each is faster (measured: 1.4 s instead of 2.5 s per run).
SINGLE_THREAD = {'VECLIB_MAXIMUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                 'MKL_NUM_THREADS': '1'}


def add_months(yyyymm, k):
    """The month k months after yyyymm (k may be negative)."""
    index = (yyyymm // 100) * 12 + yyyymm % 100 - 1 + k
    return (index // 12) * 100 + index % 12 + 1


def long_settings(settings, n_eval):
    """The same settings with a preview long enough for n_eval evaluation dates."""
    return replace(settings, preview_end=add_months(settings.preview_start, settings.window + n_eval - 1))


def pipeline_y(params, settings, seed):
    """Y_t on one synthetic panel covering exactly the preview of `settings`: array (n_eval,)."""
    params = replace(params, start=settings.preview_start, end=settings.preview_end)
    panel, baseline, additional = simulate_panel(params, seed)
    return run(by_month(panel, baseline, additional), settings).y.to_numpy()


def _job(args):
    return pipeline_y(*args)


@contextmanager
def _environment(values):
    """Temporarily set environment variables (read by worker processes when they start)."""
    old = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def pipeline_ys(params, settings, seeds, workers=None):
    """pipeline_y on one panel per seed: array (len(seeds), n_eval). Results do not depend on workers.

    workers=1 runs in this process; otherwise one process per worker (default: one per core).
    """
    jobs = [(params, settings, int(seed)) for seed in seeds]
    if workers == 1:
        return np.array([_job(job) for job in jobs])
    with _environment(SINGLE_THREAD), ProcessPoolExecutor(workers) as pool:
        return np.array(list(pool.map(_job, jobs)))


def oracle_theta(params, settings, n_panels=40, n_eval=1000, seed=ORACLE_SEED, workers=None):
    """Approximate theta* by the mean of Y_t over n_panels independent panels of n_eval dates each.

    The panels are independent, so the se of theta* follows from the spread of their means, and
    omega = n_eval Var(panel mean) estimates the long-run variance (roughly, from n_panels values).
    `ratio` = se(theta*) / se(mean over one preview) = sqrt(settings.n_eval / (n_panels n_eval)):
    an error of theta* of `ratio` preview standard errors lowers the coverage of a 95% interval by
    about 0.03 ratio^2 (0.03 points at ratio 0.1), so it should stay small.
    """
    ys = pipeline_ys(params, long_settings(settings, n_eval), range(seed, seed + n_panels), workers)
    means = ys.mean(axis=1)
    se = means.std(ddof=1) / np.sqrt(n_panels)
    return {'theta': ys.mean(), 'se': se, 'ratio': np.sqrt(settings.n_eval / (n_panels * n_eval)),
            'sd_y': ys.std(), 'omega': n_eval * means.var(ddof=1), 'n_panels': n_panels, 'n_eval': n_eval}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('step', choices=['oracle'])
    parser.add_argument('--panels', type=int, default=40, help='independent long panels per design')
    parser.add_argument('--months', type=int, default=1000, help='evaluation dates per long panel')
    parser.add_argument('--workers', type=int, default=None)
    args = parser.parse_args()
    settings = Settings()

    rows = []
    for name, params in DESIGNS.items():
        rows.append({'design': name, **oracle_theta(params, settings, args.panels, args.months,
                                                    workers=args.workers)})
        print(f"{name:9s} theta* = {rows[-1]['theta']:.5f} (se {rows[-1]['se']:.5f})", flush=True)
    table = pd.DataFrame(rows)
    out = ROOT / 'data' / 'results' / 'level2_oracle.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    meta = {'settings': settings.to_dict(), 'seed': ORACLE_SEED,
            'designs': {k: v.to_dict() for k, v in DESIGNS.items()}}
    out.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    print(table.to_string(index=False))
    print(f'Saved {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
