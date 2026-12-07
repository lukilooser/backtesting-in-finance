"""Momentum sign diagnostic (scripts/momentum_sign.py), on small made-up panels."""
import numpy as np
import pandas as pd
import pytest
from config import Settings
from momentum_sign import reference_gap, sign_series, summary
from pipeline import by_month, run
from synthetic import PanelParams, simulate_panel

SETTINGS = Settings(preview_start=199601, preview_end=200412, window=24, validation_months=6)


@pytest.fixture(scope='module')
def panel_and_series():
    panel, b, _ = simulate_panel(PanelParams(n_stocks=40, start=199601, end=200412, n_baseline=6,
                                             n_additional=4), seed=5)
    panel = panel.sort_values(['yyyymm', 'permno'], kind='stable').reset_index(drop=True)
    return panel, b, sign_series(panel, b, SETTINGS, feature=b[0])


def test_the_model_book_is_the_fixed_book_or_its_reverse(panel_and_series):
    _, _, series = panel_and_series
    assert len(series) == SETTINGS.n_eval
    np.testing.assert_allclose(series.gross_model, np.sign(series.slope) * series.gross_fixed, atol=1e-12)


def test_net_books_reproduce_the_pipeline(panel_and_series):
    panel, b, series = panel_and_series
    one = run(by_month(panel, b[:1], [], SETTINGS), SETTINGS)
    full = run(by_month(panel, b, [], SETTINGS), SETTINGS)
    np.testing.assert_allclose(series.net_model, one.q0, atol=1e-12)
    np.testing.assert_allclose(series.net_b, full.q0, atol=1e-12)
    books = pd.DataFrame({'one_feature': one.q0.to_numpy(), 'price_b': full.q0.to_numpy()}, index=one.yyyymm)
    assert max(reference_gap(series, books).values()) < 1e-12


def test_summary_splits_the_periods_and_the_bets():
    series = pd.DataFrame({'yyyymm': [200901, 200902, 201001, 201002],
                           'slope': [0.5, -0.5, -0.2, 0.1],
                           'gross_fixed': [-0.10, 0.02, 0.03, 0.01], 'gross_model': [-0.10, -0.02, -0.03, 0.01],
                           'net_fixed': 0.0, 'net_model': 0.0, 'net_b': 0.0, 'b_corr_feature': 0.5})
    table = summary(series).set_index('period')
    assert table.loc['2005-2019', 'months'] == 4 and table.loc['2005-2019', 'share_against'] == 0.5
    assert table.loc['2005-2019', 'fixed_when_long'] == pytest.approx(-0.045)
    assert table.loc['2005-2019', 'fixed_when_short'] == pytest.approx(0.025)
    assert table.loc['2005-2019 without 2009', 'months'] == 2 and table.loc['2009', 'months'] == 2
