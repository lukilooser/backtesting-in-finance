"""Level 2 coverage study: output format, reuse of saved series, and the dependence summary."""
import numpy as np
import pandas as pd
import pytest
from coverage_level2 import dependence, read_oracle, run_study


def test_run_study_scores_the_level1_methods_on_pipeline_series(small_params, small_settings):
    oracle = {'small': 0.004}
    results, ys = run_study({'small': small_params}, small_settings, oracle, n_rep=3, workers=1)
    assert ys['small'].shape == (3, small_settings.n_eval)
    assert {'naive', 'hac_rule', 'boot_rule', 'oracle'} <= set(results.method)
    assert (results.n == small_settings.n_eval).all() and (results.design == 'small').all()
    # Given the same series, the study does not simulate again and gives the same table.
    again, _ = run_study({'small': small_params}, small_settings, oracle, n_rep=99, ys=ys)
    pd.testing.assert_frame_equal(results, again)


def test_oracle_interval_uses_the_spread_of_y_bar_across_replications(small_params, small_settings):
    """The oracle's Omega is n Var(Y_bar) across the series, so its se is exactly sd(Y_bar)."""
    results, ys = run_study({'small': small_params}, small_settings, {'small': 0.0}, n_rep=3, workers=1)
    table = results.set_index('method')
    sd_ybar = ys['small'].mean(axis=1).std(ddof=1)
    assert table.sd_ybar['oracle'] == pytest.approx(sd_ybar)
    assert table.mean_width['oracle'] == pytest.approx(2 * 1.959964 * sd_ybar, rel=1e-6)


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
    with pytest.raises(SystemExit, match='level2.py oracle'):
        read_oracle(tmp_path / 'level2_oracle.csv')
