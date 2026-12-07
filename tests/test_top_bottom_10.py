"""Equal-weighted top/bottom 10% book (scripts/top_bottom_10.py), on small synthetic panels only."""
import numpy as np
import pandas as pd
from config import Settings
from synthetic import PanelParams, simulate_panel
from top_bottom_10 import TRIES, VARIANT, by_period, ten_settings, top_bottom_10

SETTINGS = Settings(preview_start=199601, preview_end=200412, window=24, validation_months=6)


def test_the_variant_changes_only_the_book():
    base, ten = Settings(), ten_settings()
    assert VARIANT == {'book': 'top_bottom', 'book_fraction': 0.1} and TRIES == 18
    assert {k for k, v in ten.to_dict().items() if v != base.to_dict()[k]} == {'book', 'book_fraction'}


def test_by_period_reports_both_bounds_and_skips_short_periods():
    rng = np.random.default_rng(0)
    index = pd.Index([y * 100 + m for y in range(1985, 2020) for m in range(1, 13)], name='yyyymm')
    frame = pd.DataFrame({c: rng.normal(0.001, 0.01, len(index)) for c in ('q0', 'q1', 'y')}, index=index)
    frame['turnover0'] = frame['turnover1'] = 1.0
    table = by_period({'rank': frame}, terms=8)
    assert list(table.period) == ['1968-1999', '1990-2004', '2005-2019', '1990-2019']
    assert table.months.tolist() == [180, 180, 180, 360]
    assert (table.ewc_low_bonferroni < table.ewc_low).all() and table.p_value.between(0, 1).all()
    short = by_period({'rank': frame.loc[201801:]}, terms=8)
    assert short.empty


def test_runs_both_parts_and_the_long_history_matches_the_variant(tmp_path):
    panel, b, z = simulate_panel(PanelParams(n_stocks=60, start=199101, end=200412, n_baseline=6, n_additional=4,
                                             corr_zb=0.3), seed=6)
    history = Settings(preview_start=199101, preview_end=200412, window=24, validation_months=6)
    table, periods, meta = top_bottom_10(panel, b, z, SETTINGS, history, tmp_path, 'test')
    assert list(table.variant) == ['top_bottom_10'] and set(periods.book) <= {'rank', 'top_bottom_10'}
    assert meta['reference_gaps']['ten_vs_official'] < 1e-12
    for output in ('variants.csv', 'long_history.csv', 'by_period.csv', 'run.json'):
        assert (tmp_path / output).exists()
