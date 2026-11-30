"""Naive and HAC confidence intervals: hand-checked values, properties of the formulas, input checks."""
import numpy as np
import pytest
from inference import (
    SELF_NORMALISED_CRITICAL,
    Interval,
    andrews_lag,
    autocovariance,
    hac_ci,
    influence_ci,
    known_variance_ci,
    long_run_variance,
    naive_ci,
    newey_west_lag,
    self_normalised_ci,
)

Y = [1.0, 2.0, 4.0, 5.0]  # mean 3, deviations (-2, -1, 1, 2)


def test_naive_by_hand():
    # s^2 = (4 + 1 + 1 + 4) / 3 = 10/3, se = sqrt(10/3) / 2.
    ci = naive_ci(Y)
    se = np.sqrt(10 / 3) / 2
    assert isinstance(ci, Interval)
    assert ci.estimate == pytest.approx(3.0)
    assert ci.se == pytest.approx(se)
    assert ci.low == pytest.approx(3 - 1.959964 * se, rel=1e-6)
    assert ci.high == pytest.approx(3 + 1.959964 * se, rel=1e-6)
    assert ci.width == pytest.approx(2 * 1.959964 * se, rel=1e-6)


def test_level_sets_the_quantile():
    se = naive_ci(Y).se
    assert naive_ci(Y, level=0.90).width == pytest.approx(2 * 1.644854 * se, rel=1e-6)
    assert naive_ci(Y, level=0.99).width > naive_ci(Y).width > naive_ci(Y, level=0.90).width


def test_interval_is_centred_and_shrinks_like_sqrt_n():
    y = np.random.default_rng(0).normal(size=50)
    ci = naive_ci(y)
    assert (ci.low + ci.high) / 2 == pytest.approx(y.mean())
    # Four copies of the same data: same mean and almost the same s_Y, so width / 2.
    big = naive_ci(np.tile(y, 4))
    assert big.width == pytest.approx(ci.width / 2, rel=0.01)


def test_autocovariance_by_hand():
    # Divisor n = 4 for every lag, not n - h.
    assert autocovariance(Y, 0) == pytest.approx(10 / 4)
    assert autocovariance(Y, 1) == pytest.approx((2 - 1 + 2) / 4)   # (-1)(-2) + (1)(-1) + (2)(1)
    assert autocovariance(Y, 2) == pytest.approx((-2 - 2) / 4)      # (1)(-2) + (2)(-1)
    assert autocovariance(Y, 3) == pytest.approx(-4 / 4)            # (2)(-2)


def test_long_run_variance_by_hand():
    # k = 2: gamma_0 + 2 (2/3) gamma_1 + 2 (1/3) gamma_2 = 2.5 + 1 - 2/3.
    assert long_run_variance(Y, 2) == pytest.approx(2.5 + 4 / 3 * 0.75 - 2 / 3)


def test_long_run_variance_matches_a_direct_loop():
    """Formulas (3)-(4) written as plainly as possible, as an independent implementation."""
    y = np.random.default_rng(1).normal(size=37)
    n, k, m = len(y), 5, y.mean()
    gamma = [sum((y[t] - m) * (y[t - h] - m) for t in range(h, n)) / n for h in range(k + 1)]
    direct = gamma[0] + 2 * sum((1 - h / (k + 1)) * gamma[h] for h in range(1, k + 1))
    assert long_run_variance(y, k) == pytest.approx(direct)


def test_hac_with_no_lags_is_naive_up_to_the_divisor():
    # k = 0: Omega = gamma_0 = (n - 1)/n s^2, so se_HAC = sqrt((n - 1)/n) se_naive.
    y = np.random.default_rng(2).normal(size=30)
    assert hac_ci(y, k=0).se == pytest.approx(np.sqrt(29 / 30) * naive_ci(y).se)
    assert hac_ci(y, k=0).estimate == naive_ci(y).estimate


def test_bartlett_weights_keep_the_variance_non_negative():
    # Alternating series: strongly negative autocovariances. Unweighted sums would go below 0
    # (k = 1: gamma_0 + 2 gamma_1 < 0), Bartlett weights must not.
    y = np.tile([1.0, -1.0], 20)
    assert autocovariance(y, 0) + 2 * autocovariance(y, 1) < 0
    for k in range(len(y)):
        assert long_run_variance(y, k) >= -1e-12


def test_hac_recovers_the_long_run_variance_of_an_ar1():
    # AR(1) with unit innovations: Omega = 1 / (1 - phi)^2 = 4 for phi = 0.5, gamma_0 = 4/3.
    rng = np.random.default_rng(3)
    phi, n = 0.5, 200_000
    e = rng.normal(size=n)
    y = np.empty(n)
    y[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + e[t]
    assert long_run_variance(y, 60) == pytest.approx(4.0, rel=0.05)
    # The naive variance misses the dependence by the factor (1 + phi) / (1 - phi) = 3.
    assert long_run_variance(y, 60) / autocovariance(y, 0) == pytest.approx(3.0, rel=0.05)


def test_hac_uses_the_rule_of_thumb_by_default():
    y = np.random.default_rng(4).normal(size=180)
    assert newey_west_lag(180) == 4
    assert hac_ci(y) == hac_ci(y, k=4)
    assert newey_west_lag(2) == 1  # never k >= n


def test_constant_series_gives_a_zero_width_interval():
    ci = hac_ci(np.full(10, 0.5), k=2)
    assert ci.se == 0 and ci.low == ci.high == 0.5


def andrews_by_hand(y, max_rho=0.97):
    """Andrews (1991) AR(1) plug-in written out step by step, as an independent implementation."""
    y = np.asarray(y, dtype=float)
    d = y - y.mean()
    rho = (d[1:] @ d[:-1]) / (d @ d)
    rho = max(min(rho, max_rho), -max_rho)
    alpha = 4 * rho ** 2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
    k = round(1.1447 * (alpha * len(y)) ** (1 / 3)) - 1
    return min(max(k, 0), len(y) - 1)


def ar1(phi, n, seed):
    rng = np.random.default_rng(seed)
    y = np.empty(n)
    y[0] = rng.normal() / np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + rng.normal()
    return y


def test_andrews_matches_the_formula_written_by_hand():
    for seed, phi in enumerate([0.0, 0.3, 0.6, -0.4]):
        y = ar1(phi, 180, seed)
        assert andrews_lag(y) == andrews_by_hand(y)


def test_andrews_values_announced_in_the_docstring():
    # rho = 0.3: alpha = 0.36 / (0.49 * 1.69) = 0.4347, S = 1.1447 (0.4347 * 180)^(1/3) = 4.90 -> k = 4.
    # rho = 0.6: alpha = 1.44 / (0.16 * 2.56) = 3.516, S = 1.1447 (3.516 * 180)^(1/3) = 9.82 -> k = 9.
    for rho, k in [(0.3, 4), (0.6, 9)]:
        alpha = 4 * rho ** 2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
        assert round(1.1447 * (alpha * 180) ** (1 / 3)) - 1 == k


def test_andrews_adapts_to_the_dependence():
    # Average over many series: no lags without dependence, more lags with stronger dependence.
    mean_k = {phi: np.mean([andrews_lag(ar1(phi, 180, seed)) for seed in range(200)]) for phi in (0, 0.3, 0.6)}
    assert mean_k[0] < 1
    assert mean_k[0] < mean_k[0.3] < mean_k[0.6]
    assert mean_k[0.3] == pytest.approx(4, abs=0.6)
    assert mean_k[0.6] == pytest.approx(9, abs=0.8)


def test_andrews_grows_like_the_cube_root_of_n():
    # Same rho, 8 times more data: about twice the bandwidth S, so k + 1 roughly doubles.
    small = np.mean([andrews_lag(ar1(0.5, 500, seed)) + 1 for seed in range(50)])
    large = np.mean([andrews_lag(ar1(0.5, 4000, seed)) + 1 for seed in range(50)])
    assert large / small == pytest.approx(2, rel=0.1)


def test_andrews_caps_rho_and_stays_below_n():
    # A long trend has rho_hat = 0.994 and an alternating series -0.998: both capped at |rho| = 0.97.
    # alpha(0.97) = 1077.5; at n = 500, S = 1.1447 (1077.5 * 500)^(1/3) = 93.1 -> k = 92.
    trend, alternating = np.arange(500.0), np.tile([1.0, -1.0], 250)
    assert andrews_lag(trend) == andrews_lag(alternating) == 92
    # Alternating, n = 10: rho_hat = -0.9 gives S = 11.0, i.e. k = 10 > n - 1, so k = 9.
    assert andrews_lag(np.tile([1.0, -1.0], 5)) == 9
    assert andrews_lag(np.full(20, 3.0)) == 0          # constant series: no dependence to correct


def test_hac_with_andrews_bandwidth():
    y = ar1(0.6, 180, 0)
    assert hac_ci(y, k='andrews') == hac_ci(y, k=andrews_lag(y))
    with pytest.raises(ValueError):
        hac_ci(y, k='andrew')


def test_self_normalised_by_hand():
    # Partial sums of the deviations (-2, -1, 1, 2): -2, -3, -2, 0, so V_n = (4 + 9 + 4 + 0) / 16 = 17/16
    # and the half-width is sqrt(45.40 V_n / n) = sqrt(45.40 * 17 / 64) = 3.4727.
    ci = self_normalised_ci(Y)
    assert ci.estimate == pytest.approx(3.0)
    assert ci.se == pytest.approx(np.sqrt(17 / 16 / 4))
    assert ci.high - 3 == pytest.approx(np.sqrt(45.40 * 17 / 64))
    assert 3 - ci.low == pytest.approx(ci.high - 3)


def test_self_normalised_critical_values_match_the_brownian_limit():
    """U = W(1)^2 / int (W(r) - r W(1))^2 dr, simulated on a grid of 1000 steps."""
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(4):
        w = np.cumsum(rng.standard_normal((5000, 1000)), axis=1) / np.sqrt(1000)
        bridge = w - np.arange(1, 1001) / 1000 * w[:, -1:]
        draws.append(w[:, -1] ** 2 / (bridge ** 2).mean(axis=1))
    u = np.concatenate(draws)
    for level, rel in [(0.80, 0.05), (0.90, 0.05), (0.95, 0.06), (0.99, 0.12)]:
        assert np.quantile(u, level) == pytest.approx(SELF_NORMALISED_CRITICAL[level], rel=rel)


def test_self_normalised_is_location_scale_equivariant():
    y = ar1(0.5, 100, 1)
    ci, moved = self_normalised_ci(y), self_normalised_ci(3 + 2 * y)
    assert moved.low == pytest.approx(3 + 2 * ci.low)
    assert moved.high == pytest.approx(3 + 2 * ci.high)


def test_self_normalised_edge_cases():
    ci = self_normalised_ci(np.full(10, 0.5))
    assert ci.low == ci.high == 0.5
    assert self_normalised_ci(Y, level=0.99).width > self_normalised_ci(Y).width > self_normalised_ci(
        Y, level=0.90).width
    with pytest.raises(ValueError):
        self_normalised_ci(Y, level=0.85)   # only the levels with a critical value


def test_influence_ci_reproduces_the_mean_intervals():
    y = ar1(0.4, 120, 3)
    psi = y - y.mean()
    assert influence_ci(y.mean(), psi, 'hac', k=4) == hac_ci(y, k=4)
    assert influence_ci(y.mean(), psi, 'hac', k='andrews') == hac_ci(y, k='andrews')
    assert influence_ci(y.mean(), psi, 'hac') == hac_ci(y)
    assert np.allclose(influence_ci(y.mean(), psi, 'self_norm'), self_normalised_ci(y))
    with pytest.raises(ValueError):
        influence_ci(y.mean(), psi, 'bootstrap')
    with pytest.raises(ValueError):
        influence_ci(y.mean(), psi, 'hac', k='andrew')


def test_known_variance_interval():
    ci = known_variance_ci(Y, omega=4.0)
    assert ci.estimate == pytest.approx(3.0)
    assert ci.se == pytest.approx(1.0)   # sqrt(4 / 4)
    with pytest.raises(ValueError):
        known_variance_ci(Y, omega=-1.0)


@pytest.mark.parametrize('bad',[[1.0], [], [1.0, np.nan, 2.0], [1.0, np.inf], [[1.0, 2.0], [3.0, 4.0]]])
def test_invalid_series_are_rejected(bad):
    with pytest.raises(ValueError):
        naive_ci(bad)
    with pytest.raises(ValueError):
        hac_ci(bad, k=0)


@pytest.mark.parametrize('k', [-1, 4, 10, 1.5])
def test_invalid_bandwidths_are_rejected(k):
    with pytest.raises(ValueError):
        long_run_variance(Y, k)


@pytest.mark.parametrize('level', [0, 1, 95])
def test_invalid_levels_are_rejected(level):
    with pytest.raises(ValueError):
        naive_ci(Y, level=level)
