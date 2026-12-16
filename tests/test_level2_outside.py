"""Outside data on simulated stock panels: timeline layout, baseline-only summaries, scoring of the outside-data methods."""
import dataclasses

import numpy as np
import pandas as pd
import pytest
from inference import newey_west_lag
from level2_outside import METHODS, oracle_thetas, replication, run_study, summaries
from outside_data import cross_fit, ppi_plus_ci


def test_summaries_use_only_returns_and_are_computed_on_every_month():
    panel = pd.DataFrame({'yyyymm': [200001, 200001, 200002, 200002, 200003, 200003],
                          'target_ret_1m': [0.01, 0.03, -0.04, -0.02, 0.05, 0.07]})
    x = summaries(panel)                                 # market moves 0.02, -0.03, 0.06; mean 0.0167
    assert x.shape == (3, 2)
    np.testing.assert_allclose(x[:, 0], np.abs([0.02, -0.03, 0.06] - np.mean([0.02, -0.03, 0.06])))
    np.testing.assert_allclose(x[1, 1], np.sqrt((0.02 ** 2 + 0.03 ** 2) / 2))


def test_timeline_has_outside_months_then_training_months_then_the_preview(small_params, small_settings):
    y, x = replication(small_params, small_settings, outside=30, seed=0)
    n, window = small_settings.n_eval, small_settings.window
    assert len(y) == len(x) == 30 + window + n
    assert np.isnan(y[:30 + window]).all() and np.isfinite(y[-n:]).all()
    assert np.isfinite(x).all()


def test_same_seed_gives_the_same_timeline(small_params, small_settings):
    """Replications are reproducible: same seed and outside length, same Y_t and X_t."""
    a = replication(small_params, small_settings, outside=20, seed=1)
    b = replication(small_params, small_settings, outside=20, seed=1)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_run_study_scores_every_method(small_params, small_settings):
    designs = {'small': dataclasses.replace(small_params, signal_regime=1.0)}
    results, stored = run_study(designs, small_settings, {'small': 0.004}, n_rep=3, outside=24, workers=1)
    assert list(results.method) == METHODS
    assert stored['small'][0].shape == (3, 24 + small_settings.window + small_settings.n_eval)
    lambdas = results.set_index('method').mean_lambda
    assert lambdas[['ppi++', 'ppi++_poly']].between(0, 1).all()
    # The oracle bound's se is the sd of Y_bar across the replications (one-sided 90%: z = 1.2816).
    oracle = results.set_index('method').loc['oracle']
    assert oracle.margin == pytest.approx(1.2815516 * oracle.sd_ybar, rel=1e-6)
    # The PPI++ oracle uses the sd of the PPI++ estimate across the same replications.
    ys, xs = stored['small']
    k = newey_west_lag(small_settings.n_eval)
    estimates = [ppi_plus_ci(y, cross_fit(y, x), k=k).estimate for y, x in zip(ys, xs)]
    ppi_oracle = results.set_index('method').loc['ppi++_oracle']
    assert ppi_oracle.margin == pytest.approx(1.2815516 * np.std(estimates, ddof=1), rel=1e-6)


def test_cached_oracle_is_read_back_without_recomputing(tmp_path):
    path = tmp_path / 'oracle.csv'
    pd.DataFrame({'design': ['a'], 'theta': [0.004], 'se': [1e-5]}).to_csv(path, index=False)
    assert oracle_thetas({'a': None}, settings=None, path=path) == {'a': 0.004}
