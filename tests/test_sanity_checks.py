"""Sanity checks of the data and of the model (scripts/sanity_checks.py), on small made-up panels."""
import numpy as np
import pandas as pd
import pytest
import sanity_checks
from config import Settings
from synthetic import PanelParams, simulate_panel

SETTINGS = Settings(preview_start=199601, preview_end=200412, window=24, validation_months=6)


def test_timing_check_finds_the_next_month_return():
    months = [200001, 200002, 200003, 200004]
    rets = {1: [0.01, -0.02, 0.03, 0.04], 2: [0.05, 0.06, -0.07, 0.08]}
    rows = [{'permno': p, 'yyyymm': m, 'STreversal': r[i], 'target_ret_1m': r[i + 1] if i + 1 < 4 else np.nan}
            for p, r in rets.items() for i, m in enumerate(months)]
    out = sanity_checks.timing_check(pd.DataFrame(rows))
    assert out['pairs'] == 6 and out['share_equal'] == 1.0 and out['corr'] == pytest.approx(1.0)
    shifted = pd.DataFrame(rows).assign(target_ret_1m=lambda d: d.STreversal)      # same-month outcome: a bug
    assert sanity_checks.timing_check(shifted)['share_equal'] < 1


def test_sorted_book_is_long_high_short_low():
    panel = pd.DataFrame({'yyyymm': [1] * 4 + [2] * 4, 'f': [1, 2, 3, 4, 4, 3, 2, np.nan],
                          'target_ret_1m': [-0.02, -0.01, 0.01, 0.02, 0.03, 0.0, 0.0, 0.5]})
    q = sanity_checks.sorted_book(panel, 'f')
    # month 1: centred ranks -3/8, -1/8, 1/8, 3/8 -> weights -3/4, -1/4, 1/4, 3/4
    assert q[1] == pytest.approx(0.75 * 0.02 + 0.25 * 0.01 + 0.25 * 0.01 + 0.75 * 0.02)
    assert q[2] == pytest.approx(0.03)                           # the stock without the feature is left out


def test_summary_splits_the_periods():
    q = pd.Series([0.01, 0.03, -0.01, 0.02], index=[199001, 199002, 200601, 200602])
    out = sanity_checks.summary(q)
    assert out['1968-1999']['months'] == 2 and out['1968-1999']['mean'] == pytest.approx(0.02)
    assert out['2005-2019']['months'] == 2 and out['2000-2004']['months'] == 0 and out['whole']['months'] == 4


def test_ladder_finds_the_oracle_and_not_the_noise(tmp_path):
    panel, b, z = simulate_panel(PanelParams(n_stocks=40, start=199401, end=200412, n_baseline=8, n_additional=6),
                                 seed=3)
    meta = sanity_checks.sanity_checks(panel, b[:3], b, z[:3], z[3:], SETTINGS, tmp_path, 'test')
    books = pd.read_csv(tmp_path / 'ladder_books.csv', index_col=0)
    assert list(books) == ['one_feature', 'classic', 'price_b', 'price_b_z', 'price_b_z_again', 'all_predictors',
                           'ols_price_b', 'ols_price_b_z', 'noise', 'noise_oracle']
    assert len(books) == SETTINGS.n_eval
    np.testing.assert_allclose(books.price_b_z, books.price_b_z_again)      # the same model in two runs
    assert books.noise_oracle.mean() > 10 * abs(books.noise.mean()) and books.noise_oracle.mean() > 0.05
    table = pd.read_csv(tmp_path / 'ladder.csv')
    assert set(table.n_features[table.book == 'all_predictors']) == {14}
    assert meta['timing'] is None and (tmp_path / 'single_features.csv').exists()
