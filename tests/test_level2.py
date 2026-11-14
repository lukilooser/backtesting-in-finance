"""Level 2 runner: month arithmetic, one pipeline run per seed, parallel = serial, oracle theta*."""
import numpy as np
import pytest
from level2 import add_months, long_settings, oracle_theta, pipeline_y, pipeline_ys


@pytest.mark.parametrize(('start', 'k', 'expected'), [
    (200001, 0, 200001), (200001, 11, 200012), (200001, 12, 200101), (200012, 1, 200101),
    (200001, -1, 199912), (200005, 1000, 208309),
])
def test_add_months(start, k, expected):
    assert add_months(start, k) == expected


def test_long_settings_change_only_the_preview_end(small_settings):
    long = long_settings(small_settings, 500)
    assert long.n_eval == 500 and long.preview_start == small_settings.preview_start
    assert long.to_dict() | {'preview_end': None} == small_settings.to_dict() | {'preview_end': None}


def test_pipeline_y_has_one_value_per_evaluation_date(small_params, small_settings):
    y = pipeline_y(small_params, small_settings, seed=1)
    assert y.shape == (small_settings.n_eval,) and np.isfinite(y).all()
    np.testing.assert_array_equal(y, pipeline_y(small_params, small_settings, seed=1))
    assert not np.allclose(y, pipeline_y(small_params, small_settings, seed=2))


def test_parallel_equals_serial(small_params, small_settings):
    serial = pipeline_ys(small_params, small_settings, seeds=[3, 4, 5], workers=1)
    assert serial.shape == (3, small_settings.n_eval)
    np.testing.assert_array_equal(serial[1], pipeline_y(small_params, small_settings, seed=4))
    np.testing.assert_array_equal(serial, pipeline_ys(small_params, small_settings, seeds=[3, 4, 5], workers=2))


def test_oracle_is_the_mean_of_independent_long_panels(small_params, small_settings):
    out = oracle_theta(small_params, small_settings, n_panels=3, n_eval=60, seed=7, workers=1)
    ys = pipeline_ys(small_params, long_settings(small_settings, 60), seeds=[7, 8, 9], workers=1)
    assert out['theta'] == pytest.approx(ys.mean())
    assert out['se'] == pytest.approx(ys.mean(axis=1).std(ddof=1) / np.sqrt(3))
    assert out['omega'] == pytest.approx(60 * ys.mean(axis=1).var(ddof=1))
    assert out['ratio'] == pytest.approx(np.sqrt(small_settings.n_eval / 180))
