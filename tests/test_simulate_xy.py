"""Simulator for the outside-data methods: layout of the timeline and the statistical properties of each knob."""
import dataclasses

import numpy as np
import pytest
from simulate_xy import XYParams, simulate_xy
from simulate_y import YParams

IID = YParams(phi=0.0, vol_ratio=1.0, tail_df=None)


def test_shapes_and_preview_layout():
    y, x = simulate_xy(XYParams(n_noise=2), n=10, m=7, n_series=3, seed=0, n_after=2)
    assert y.shape == (3, 17) and x.shape == (3, 17, 3)
    preview = np.isfinite(y)
    assert (preview == preview[0]).all()                      # same layout for every series
    assert np.flatnonzero(preview[0]).tolist() == list(range(5, 15))   # 5 dates before, 2 after
    assert np.isfinite(x).all()


def test_same_seed_same_draws_and_common_random_numbers():
    a = simulate_xy(XYParams(), n=20, m=10, n_series=2, seed=1)
    b = simulate_xy(XYParams(), n=20, m=10, n_series=2, seed=1)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    # Changing how much X explains keeps the summaries themselves unchanged.
    c = simulate_xy(XYParams(r2=0.7, nonlinear=0.5), n=20, m=10, n_series=2, seed=1)
    np.testing.assert_array_equal(a[1], c[1])
    assert not np.allclose(a[0][np.isfinite(a[0])], c[0][np.isfinite(c[0])])


def long_series(**kwargs):
    """One long preview (40 000 dates) with i.i.d. noise and i.i.d. summaries unless overridden."""
    p = XYParams(**{'x_ar': 0.0, 'noise': IID, **kwargs})
    y, x = simulate_xy(p, n=40_000, m=1, seed=2)
    preview = np.isfinite(y[0])
    return p, y[0][preview], x[0][preview]


def test_mean_sd_and_explained_shares():
    """r2 = 0.5, half of it nonlinear: corr(Y, x)^2 = 0.25 and corr(Y, x^2)^2 = 0.25 (tolerances
    are several standard errors with 40 000 dates)."""
    p, y, x = long_series(r2=0.5, nonlinear=0.5)
    assert y.mean() == pytest.approx(p.theta, abs=3e-4) and y.std() == pytest.approx(p.sigma, rel=0.02)
    assert np.corrcoef(y, x[:, 0])[0, 1] ** 2 == pytest.approx(0.25, abs=0.02)
    assert np.corrcoef(y, x[:, 0] ** 2)[0, 1] ** 2 == pytest.approx(0.25, abs=0.02)


def test_linear_and_nonlinear_extremes():
    _, y, x = long_series(r2=0.4, nonlinear=0.0)
    assert np.corrcoef(y, x[:, 0])[0, 1] ** 2 == pytest.approx(0.4, abs=0.02)
    assert abs(np.corrcoef(y, x[:, 0] ** 2)[0, 1]) < 0.03
    _, y, x = long_series(r2=0.4, nonlinear=1.0)
    assert abs(np.corrcoef(y, x[:, 0])[0, 1]) < 0.03           # invisible to a linear method


def test_noise_summaries_are_irrelevant():
    _, y, x = long_series(r2=0.5, n_noise=2)
    for j in (1, 2):
        assert abs(np.corrcoef(y, x[:, j])[0, 1]) < 0.03


def test_summaries_are_stationary_ar1():
    _, _, x = long_series(x_ar=0.9)
    # Mean of 40 000 AR(1) draws with coefficient 0.9: sd sqrt(19 / 40 000) = 0.022.
    assert x[:, 0].mean() == pytest.approx(0, abs=0.08) and x[:, 0].std() == pytest.approx(1, rel=0.05)
    assert np.corrcoef(x[1:, 0], x[:-1, 0])[0, 1] == pytest.approx(0.9, abs=0.01)


def test_r2_zero_leaves_only_the_level1_noise():
    """With r2 = 0, Y_t - theta is the simulate_y series with sd sigma and the noise dependence."""
    p, y, _ = long_series(r2=0.0, noise=YParams(phi=0.5, vol_ratio=1.0, tail_df=None))
    d = y - y.mean()
    assert y.std() == pytest.approx(p.sigma, rel=0.03)
    assert (d[1:] @ d[:-1]) / (d @ d) == pytest.approx(0.5, abs=0.02)


def test_g_has_mean_zero_and_variance_r2_sigma2():
    p = XYParams(r2=0.3, nonlinear=0.4)
    z = np.random.default_rng(3).standard_normal(400_000)
    g = p.g(z)
    assert g.mean() == pytest.approx(0, abs=1e-4)
    assert g.var() == pytest.approx(p.r2 * p.sigma ** 2, rel=0.02)


def test_params_round_trip_to_dict():
    p = XYParams(r2=0.2, noise=dataclasses.replace(YParams(), phi=0.1))
    assert p.to_dict()['noise']['phi'] == 0.1 and p.to_dict()['r2'] == 0.2


@pytest.mark.parametrize('kwargs', [{'sigma': 0.0}, {'r2': 1.0}, {'r2': -0.1}, {'nonlinear': 1.5},
                                    {'x_ar': 1.0}, {'n_noise': -1}, {'n_noise': 1.5}])
def test_invalid_params_are_rejected(kwargs):
    with pytest.raises(ValueError):
        XYParams(**kwargs)


@pytest.mark.parametrize('kwargs', [{'n': 1}, {'m': 0}, {'n_series': 0}, {'n_after': 11}, {'n_after': -1}])
def test_invalid_layouts_are_rejected(kwargs):
    with pytest.raises(ValueError):
        simulate_xy(XYParams(), **{'n': 20, 'm': 10, **kwargs})
