"""Level 2 coverage study: output format, scoring of stored pipeline series, and the dependence summary."""
from statistics import NormalDist

import numpy as np
import pytest
from coverage_level2 import dependence, read_oracle, run_study
from level2 import pipeline_ys


@pytest.fixture
def small_ys(small_params, small_settings):
    return {'small': pipeline_ys(small_params, small_settings, range(3), workers=1)}


def test_run_study_scores_the_level1_methods_on_pipeline_series(small_ys, small_settings):
    results, ys = run_study(['small'], {'small': 0.004}, small_ys)
    assert ys['small'].shape == (3, small_settings.n_eval)
    assert {'naive', 'hac_rule', 'boot_rule', 'oracle'} <= set(results.method)
    assert (results.n == small_settings.n_eval).all() and (results.design == 'small').all()
    assert {'margin', 'buy', 'false_buy', 'mde'} <= set(results.columns)


def test_oracle_bound_uses_the_spread_of_y_bar_across_replications(small_ys):
    """The oracle's Omega is n Var(Y_bar) across the series, so its se is exactly sd(Y_bar) and its
    one-sided 90% margin 1.28 sd(Y_bar)."""
    results, ys = run_study(['small'], {'small': 0.0}, small_ys)
    table = results.set_index('method')
    sd_ybar = ys['small'].mean(axis=1).std(ddof=1)
    assert table.sd_ybar['oracle'] == pytest.approx(sd_ybar)
    assert table.margin['oracle'] == pytest.approx(NormalDist().inv_cdf(0.90) * sd_ybar, rel=1e-6)


def test_dependence_summary_of_known_series():
    rng = np.random.default_rng(0)
    iid = rng.normal(size=(50, 400))
    acf1, ratio = dependence(iid)
    assert abs(acf1) < 0.02 and ratio == pytest.approx(1, abs=0.1)
    ar = np.empty_like(iid)
    ar[:, 0] = iid[:, 0]
    for t in range(1, 400):
        ar[:, t] = 0.5 * ar[:, t - 1] + iid[:, t]
    acf1, ratio = dependence(ar)
    assert acf1 == pytest.approx(0.5, abs=0.03) and ratio > 2   # (1 + phi) / (1 - phi) = 3


def test_missing_oracle_file_stops_with_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match='coverage_level2.py'):
        read_oracle(tmp_path / 'level2_oracle.csv')
