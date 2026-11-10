"""Level 1 simulator: shape, reproducibility, and the moments the design promises."""
import dataclasses

import numpy as np
import pytest
from simulate_y import YParams, simulate_y, volatile_regimes

IID = YParams(phi=0.0, vol_ratio=1.0, tail_df=None)


def pooled_autocorrelation(y, theta, h):
    """Autocorrelation at lag h pooled over all series, around the known mean (no small-n bias)."""
    e = y - theta
    return (e[:, h:] * e[:, :-h]).mean() / (e ** 2).mean()


def test_shape_and_reproducibility():
    y = simulate_y(YParams(), n=30, n_series=5, seed=1)
    assert y.shape == (5, 30)
    np.testing.assert_array_equal(y, simulate_y(YParams(), n=30, n_series=5, seed=1))
    assert not np.allclose(y, simulate_y(YParams(), n=30, n_series=5, seed=2))


@pytest.mark.parametrize('params', [YParams(), YParams(phi=0.6), YParams(phi=-0.4, tail_df=None)])
def test_mean_sd_and_autocorrelations(params):
    y = simulate_y(params, n=200, n_series=3000, seed=0)
    assert y.mean() == pytest.approx(params.theta, abs=0.0003)
    assert y.std() == pytest.approx(params.sigma, rel=0.02)
    for h in (1, 2, 3):
        assert pooled_autocorrelation(y, params.theta, h) == pytest.approx(params.phi ** h, abs=0.02)


def test_long_run_variance_is_the_variance_of_sqrt_n_times_the_mean():
    p = YParams(phi=0.5)
    assert p.long_run_variance == pytest.approx(p.sigma ** 2 * 3)
    # Var(sqrt(n) Y_bar) -> Omega; at n = 400 the finite-n gap is below 1%.
    means = simulate_y(p, n=400, n_series=4000, seed=3).mean(axis=1)
    assert 400 * means.var() == pytest.approx(p.long_run_variance, rel=0.06)


def test_switching_everything_off_gives_iid_normal():
    y = simulate_y(IID, n=200, n_series=2000, seed=4)
    e = (y - IID.theta).ravel() / IID.sigma
    assert abs(pooled_autocorrelation(y, IID.theta, 1)) < 0.01
    assert (e ** 4).mean() - 3 == pytest.approx(0, abs=0.05)     # no excess kurtosis
    assert IID.calm_scale == pytest.approx(IID.sigma)


def test_heavy_tails_and_regimes_add_kurtosis():
    y = simulate_y(YParams(phi=0.0), n=200, n_series=2000, seed=5)
    e = (y - YParams().theta).ravel() / YParams().sigma
    assert (e ** 4).mean() - 3 > 3


def test_calm_scale_keeps_the_sd_fixed():
    # E[s^2] = s_calm^2 (0.8 + 0.2 * 4) = 1.6 s_calm^2 and Var(Y) = E[s^2] / (1 - phi^2) = sigma^2.
    p = YParams(phi=0.3, vol_ratio=2.0, p_volatile=0.2)
    assert p.calm_scale == pytest.approx(p.sigma * np.sqrt((1 - 0.09) / 1.6))


def test_regimes_have_the_right_frequency_and_spell_length():
    p = YParams()
    volatile = volatile_regimes(p, n=2000, n_series=200, rng=np.random.default_rng(6))
    assert volatile.mean() == pytest.approx(p.p_volatile, abs=0.01)
    # Mean spell length 1 / (1 - volatile_stay) = 20: entries into the volatile state vs time in it.
    entries = (volatile[:, 1:] & ~volatile[:, :-1]).sum()
    assert volatile[:, 1:].sum() / entries == pytest.approx(20, rel=0.08)


def test_same_seed_shares_the_shocks_across_phi():
    """Common random numbers: phi = 0 gives the innovations; phi > 0 must apply the AR recursion to them."""
    base = YParams(phi=0.0)
    ar = dataclasses.replace(base, phi=0.4)
    u = simulate_y(base, n=50, n_series=3, seed=7) - base.theta
    e = simulate_y(ar, n=50, n_series=3, seed=7) - ar.theta
    # e_t - phi e_{t-1} = innovation_t, whose s_calm is rescaled by sqrt(1 - phi^2).
    np.testing.assert_allclose(e[:, 1:] - 0.4 * e[:, :-1], np.sqrt(1 - 0.16) * u[:, 1:], atol=1e-12)


@pytest.mark.parametrize('change', [{'sigma': 0}, {'phi': 1.0}, {'phi': -1.0}, {'vol_ratio': 0},
                                    {'p_volatile': 0}, {'p_volatile': 0.8, 'volatile_stay': 0.1},
                                    {'tail_df': 2}])
def test_invalid_parameters_are_rejected(change):
    with pytest.raises(ValueError):
        YParams(**change)


def test_invalid_sizes_are_rejected():
    with pytest.raises(ValueError):
        simulate_y(YParams(), n=0)
