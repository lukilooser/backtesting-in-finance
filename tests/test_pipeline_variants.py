"""Pipeline variants of config.Settings (feature_scale, target, book): the defaults are the final run's pipeline."""
import dataclasses

import numpy as np
import pandas as pd
import pipeline
import pytest
from config import Settings
from synthetic import simulate_panel


def test_defaults_are_the_part0_pipeline():
    s = Settings()
    assert (s.feature_scale, s.target, s.book) == ('unit_variance', 'excess', 'rank')


@pytest.mark.parametrize('field, value', [('feature_scale', 'zscore'), ('target', 'demeaned'), ('book', 'decile'),
                                          ('book_fraction', 0.0), ('book_fraction', 0.6)])
def test_invalid_variants_are_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        Settings(**{field: value})


def test_half_scale_maps_ranks_onto_minus_half_half():
    panel = pd.DataFrame({'yyyymm': [1] * 5 + [2] * 3 + [3] * 2,
                          'f': [3.0, 1.0, 2.0, np.nan, 10.0, 5.0, 7.0, 6.0, 4.0, np.nan]})
    out = pipeline.rank_normalise(panel, ['f'], 'half')['f'].to_numpy()
    # month 1: 4 values ranked 1..4 -> (r - 1) / 3 - 0.5; missing -> 0; month 3: a single value -> 0
    np.testing.assert_allclose(out[:5], [1 / 6, -0.5, -1 / 6, 0.0, 0.5])
    np.testing.assert_allclose(out[5:8], [-0.5, 0.5, 0.0])
    np.testing.assert_allclose(out[8:], [0.0, 0.0])


def test_half_scale_is_the_part0_scale_divided_by_sqrt12_n_over_n_minus_1():
    panel = pd.DataFrame({'yyyymm': [1] * 6, 'f': [0.3, -1.0, 2.5, 0.1, 7.0, -3.0]})
    unit = pipeline.rank_normalise(panel, ['f'])['f']
    half = pipeline.rank_normalise(panel, ['f'], 'half')['f']
    np.testing.assert_allclose(half, unit / np.sqrt(12) * 6 / 5)


def test_raw_target_keeps_the_month_mean():
    panel, b, z = simulate_panel(dataclasses.replace(_params(), n_stocks=10), seed=0)
    excess = pipeline.by_month(panel, b, z)
    raw = pipeline.by_month(panel, b, z, Settings(target='raw'))
    for month in list(excess)[:5]:
        np.testing.assert_allclose(raw[month]['y'], raw[month]['ret'])
        np.testing.assert_allclose(excess[month]['y'], raw[month]['ret'] - np.nanmean(raw[month]['ret']))


def test_top_bottom_book_equal_weights_on_each_side():
    prediction = np.array([0.5, -1.0, 2.0, 0.1, -0.2, 3.0, 0.0, 1.0, -2.0, 0.3])
    w = pipeline.portfolio(prediction, np.arange(10), Settings(book='top_bottom'))
    assert w.loc[[5, 2]].tolist() == [0.5, 0.5] and w.loc[[8, 1]].tolist() == [-0.5, -0.5]
    assert (w.drop([5, 2, 8, 1]) == 0).all()
    assert w[w > 0].sum() == pytest.approx(1) and w[w < 0].sum() == pytest.approx(-1)


def test_top_bottom_book_keeps_one_stock_per_side_in_a_small_month():
    w = pipeline.portfolio(np.array([1.0, 3.0, 2.0]), np.arange(3), Settings(book='top_bottom'))
    assert w.tolist() == [-1.0, 1.0, 0.0]


def test_explicit_default_settings_reproduce_the_part0_run(small_params, small_settings):
    panel, b, z = simulate_panel(small_params, seed=2)
    implicit = pipeline.run(pipeline.by_month(panel, b, z), small_settings)
    explicit = pipeline.run(pipeline.by_month(panel, b, z, small_settings), small_settings)
    pd.testing.assert_frame_equal(implicit, explicit, check_exact=True)


@pytest.mark.parametrize('change', [{'feature_scale': 'half'}, {'book': 'top_bottom'}])
def test_every_variant_runs_and_changes_the_books(small_params, small_settings, change):
    panel, b, z = simulate_panel(small_params, seed=3)
    settings = dataclasses.replace(small_settings, **change)
    base = pipeline.run(pipeline.by_month(panel, b, z, small_settings), small_settings)
    out = pipeline.run(pipeline.by_month(panel, b, z, settings), settings)
    assert len(out) == len(base) and out[['q0', 'q1', 'y']].notna().all().all()
    assert not np.allclose(out.q1, base.q1)


def test_raw_target_changes_nothing_when_every_return_is_observed(small_params, small_settings):
    """Every rank-normalised feature sums to 0 within a month, so X'(month constant) = 0: the month mean
    of the target cannot move the ridge slopes, the penalty chosen, or the books. Only stocks without a
    next-month return (dropped from the labels, so the remaining features no longer sum to 0) can."""
    panel, b, z = simulate_panel(small_params, seed=3)
    raw = dataclasses.replace(small_settings, target='raw')
    base = pipeline.run(pipeline.by_month(panel, b, z, small_settings), small_settings)
    out = pipeline.run(pipeline.by_month(panel, b, z, raw), raw)
    np.testing.assert_allclose(out[['q0', 'q1', 'y']], base[['q0', 'q1', 'y']], atol=1e-12)
    panel.loc[panel.index % 7 == 0, 'target_ret_1m'] = np.nan
    base = pipeline.run(pipeline.by_month(panel, b, z, small_settings), small_settings)
    out = pipeline.run(pipeline.by_month(panel, b, z, raw), raw)
    assert not np.allclose(out.q1, base.q1)


def _params():
    from synthetic import PanelParams
    return PanelParams(n_stocks=40, start=199501, end=200412)
