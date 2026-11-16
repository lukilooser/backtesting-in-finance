"""Confidence intervals for theta* = E[Y_t] from the series Y_1, ..., Y_n (statement, Sections 2.2, 3.1).

In code: ci = hac_ci(out.y, k=4); ci.low, ci.high, ci.width
         ci = hac_ci(out.y, k='andrews')            (bandwidth chosen from the data, Andrews 1991)
         ci = bootstrap_ci(out.y, block_length=6)   (studentised stationary block bootstrap)
         ci = self_normalised_ci(out.y)             (self-normalisation: no bandwidth, no blocks)
Every method returns an Interval, so simulation studies can treat all methods the same way.
"""
import math
from statistics import NormalDist
from typing import NamedTuple

import numpy as np


class Interval(NamedTuple):
    """Point estimate, its standard error and the two-sided interval [low, high]."""
    estimate: float
    se: float
    low: float
    high: float

    @property
    def width(self):
        return self.high - self.low


def _series(y):
    """Check and convert the input: a 1-D series of at least 2 finite values."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError(f'expected a 1-D series, got shape {y.shape}')
    if len(y) < 2:
        raise ValueError('need at least 2 observations')
    if not np.isfinite(y).all():
        raise ValueError('the series contains missing or infinite values')
    return y


def _normal_interval(estimate, se, level):
    """estimate +/- z se, with z the (1 + level) / 2 quantile of N(0, 1) (1.96 for level 0.95)."""
    if not 0 < level < 1:
        raise ValueError(f'level must be in (0, 1), got {level}')
    z = NormalDist().inv_cdf((1 + level) / 2)
    return Interval(float(estimate), float(se), float(estimate - z * se), float(estimate + z * se))


def naive_ci(y, level=0.95):
    """Ordinary CLT interval Y_bar +/- z s_Y / sqrt(n), valid if the Y_t are i.i.d. (Section 2.2.1).

    s_Y is the sample standard deviation with 1 / (n - 1). Serial dependence is ignored.
    """
    y = _series(y)
    return _normal_interval(y.mean(), y.std(ddof=1) / np.sqrt(len(y)), level)


def autocovariance(y, h):
    """gamma_h = (1/n) sum_{t=h+1}^n (Y_t - Y_bar)(Y_{t-h} - Y_bar), formula (3).

    The divisor is n, not n - h: this keeps the Newey-West estimate non-negative.
    """
    y = _series(y)
    n = len(y)
    if not 0 <= h < n:
        raise ValueError(f'lag h must satisfy 0 <= h < n = {n}, got {h}')
    d = y - y.mean()
    return float(d[h:] @ d[:n - h] / n)


def long_run_variance(y, k):
    """Newey-West estimate of Omega = gamma_0 + 2 sum_h gamma_h, formula (4).

    Uses lags 1..k with Bartlett weights 1 - h / (k + 1), which guarantee a non-negative result.
    k = 0 gives gamma_0, the variance with divisor n.
    """
    y = _series(y)
    if not isinstance(k, (int, np.integer)) or not 0 <= k < len(y):
        raise ValueError(f'bandwidth k must be an integer with 0 <= k < n = {len(y)}, got {k}')
    omega = autocovariance(y, 0)
    for h in range(1, k + 1):
        omega += 2 * (1 - h / (k + 1)) * autocovariance(y, h)
    return omega


def newey_west_lag(n):
    """Rule-of-thumb bandwidth floor(4 (n / 100)^(2/9)) of Newey and West (1994): 4 for n = 180."""
    if n < 2:
        raise ValueError('need at least 2 observations')
    return min(math.floor(4 * (n / 100) ** (2 / 9)), n - 1)


def andrews_lag(y, max_rho=0.97):
    """Data-driven bandwidth of Andrews (1991) for the Bartlett weights, with an AR(1) plug-in.

    Approximates Y_t by an AR(1) with coefficient rho = gamma_1 / gamma_0 and uses the bandwidth that
    minimises the mean squared error of Omega_hat under that approximation:
        alpha = 4 rho^2 / ((1 - rho)^2 (1 + rho)^2),    S = 1.1447 (alpha n)^(1/3).
    Andrews' weights 1 - h / S match ours, 1 - h / (k + 1), for S = k + 1, so k = round(S) - 1,
    kept in 0..n-1. No dependence gives k = 0; rho = 0.3 gives k = 4 and rho = 0.6 gives k = 9 at n = 180.
    |rho| is capped at max_rho, since alpha explodes as rho -> 1.
    """
    y = _series(y)
    n = len(y)
    gamma_0 = autocovariance(y, 0)
    rho = autocovariance(y, 1) / gamma_0 if gamma_0 > 0 else 0.0
    rho = float(np.clip(rho, -max_rho, max_rho))
    alpha = 4 * rho ** 2 / ((1 - rho) ** 2 * (1 + rho) ** 2)
    bandwidth = 1.1447 * (alpha * n) ** (1 / 3)
    return int(min(max(round(bandwidth) - 1, 0), n - 1))


def known_variance_ci(y, omega, level=0.95):
    """Benchmark interval Y_bar +/- z sqrt(omega / n) with the TRUE long-run variance omega.

    Only possible in simulations. Comparing it with hac_ci separates the error due to estimating
    Omega from the error of the normal approximation itself.
    """
    y = _series(y)
    if omega < 0:
        raise ValueError(f'omega must be non-negative, got {omega}')
    return _normal_interval(y.mean(), np.sqrt(omega / len(y)), level)


def hac_ci(y, k=None, level=0.95):
    """CLT interval with a HAC standard error: Y_bar +/- z sqrt(Omega_hat / n), formula (5).

    `k` is the number of lags; None uses newey_west_lag(n), which depends on n only, and 'andrews'
    uses andrews_lag(y), which adapts to the dependence seen in y. The bandwidth rule should be fixed
    before looking at the results, like the other Part 0 choices.
    """
    y = _series(y)
    if k is None:
        k = newey_west_lag(len(y))
    elif isinstance(k, str):
        if k != 'andrews':
            raise ValueError(f"k must be an integer, None or 'andrews', got {k!r}")
        k = andrews_lag(y)
    return _normal_interval(y.mean(), np.sqrt(long_run_variance(y, k) / len(y)), level)


def rule_block_length(n):
    """Rule-of-thumb mean block length round(n^(1/3)) for the block bootstrap: 6 for n = 180.

    Like the HAC bandwidth, blocks must grow with n to keep the dependence, but more slowly than n.
    """
    if n < 2:
        raise ValueError('need at least 2 observations')
    return max(1, round(n ** (1 / 3)))


def stationary_indices(n, block_length, n_boot, rng):
    """Index matrix (n_boot, n) of the Politis-Romano stationary bootstrap, one resample per row.

    A resample is a sequence of blocks of consecutive dates, wrapped around the end of the series.
    Each block starts at a uniform date and has a geometric length with mean block_length: at every
    date a new block starts with probability 1 / block_length. block_length = 1 gives the i.i.d.
    bootstrap. The wrapping makes every date equally likely, so the resampled mean averages to Y_bar.
    """
    t = np.arange(n)
    new_block = rng.random((n_boot, n)) < 1 / block_length
    new_block[:, 0] = True
    starts = rng.integers(0, n, (n_boot, n))
    # Date at which the current block began, then the position reached inside that block.
    begun = np.maximum.accumulate(np.where(new_block, t, 0), axis=1)
    return (np.take_along_axis(starts, begun, axis=1) + t - begun) % n


def _long_run_variances(d, k):
    """long_run_variance for every row of d at once; the rows must already be demeaned."""
    n = d.shape[1]
    omega = (d * d).sum(axis=1) / n
    for h in range(1, k + 1):
        omega += 2 * (1 - h / (k + 1)) * (d[:, h:] * d[:, :n - h]).sum(axis=1) / n
    return omega


def bootstrap_ci(y, block_length=None, k=None, n_boot=999, level=0.95, seed=0):
    """Studentised stationary block bootstrap interval for theta* (statement, Section 3.1.2).

    Draws n_boot stationary-bootstrap resamples of y with mean block length `block_length` (None uses
    rule_block_length(n)). In each one, recomputes the mean and its HAC standard error with the same
    bandwidth k as hac_ci (None uses newey_west_lag(n)), and forms T* = (Y*_bar - Y_bar) / se*.
    With se the HAC standard error of y and q* the quantiles of T*, the interval is
        [Y_bar - q*_{(1 + level)/2} se,  Y_bar - q*_{(1 - level)/2} se].
    The bootstrap quantiles replace the N(0, 1) ones of hac_ci: they reflect the skewness of Y_t and
    the error made in estimating Omega, so the interval need not be symmetric around Y_bar.
    The same seed gives the same resampling indices for every series (common random numbers).
    """
    y = _series(y)
    n = len(y)
    block_length = rule_block_length(n) if block_length is None else block_length
    k = newey_west_lag(n) if k is None else k
    if not block_length >= 1:
        raise ValueError(f'block_length must be at least 1, got {block_length}')
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError(f'n_boot must be a positive integer, got {n_boot}')
    if not 0 < level < 1:
        raise ValueError(f'level must be in (0, 1), got {level}')

    estimate, se = y.mean(), np.sqrt(long_run_variance(y, k) / n)
    if se == 0:
        return Interval(float(estimate), 0.0, float(estimate), float(estimate))
    resamples = y[stationary_indices(n, block_length, n_boot, np.random.default_rng(seed))]
    means = resamples.mean(axis=1)
    se_boot = np.sqrt(_long_run_variances(resamples - means[:, None], k) / n)
    with np.errstate(divide='ignore', invalid='ignore'):
        t_stats = (means - estimate) / se_boot
    t_stats = t_stats[np.isfinite(t_stats)]  # a constant resample has se* = 0
    if not len(t_stats):
        raise ValueError('every bootstrap resample is constant')
    q_low, q_high = np.quantile(t_stats, [(1 - level) / 2, (1 + level) / 2])
    return Interval(float(estimate), float(se), float(estimate - q_high * se), float(estimate - q_low * se))


# Quantiles of U = W(1)^2 / int_0^1 (W(r) - r W(1))^2 dr, W a standard Brownian motion (Lobato 2001,
# Table 1; Shao 2010). Checked by simulation in tests/test_inference.py.
SELF_NORMALISED_CRITICAL = {0.90: 28.31, 0.95: 45.40, 0.99: 99.76}


def self_normalised_ci(y, level=0.95):
    """Self-normalised interval for theta* (Shao 2010; statement, Section 3.1.3). No bandwidth, no blocks.

    Instead of estimating Omega, divides by a statistic built from the partial sums of the demeaned series,
        V_n = (1/n^2) sum_{t=1}^n S_t^2,    S_t = sum_{j<=t} (Y_j - Y_bar),
    which is proportional to Omega in the limit, so Omega cancels: n (Y_bar - theta*)^2 / V_n tends to U,
    a law free of Omega whose quantiles are tabulated (45.40 at 95%). The interval is
        Y_bar +/- sqrt(c V_n / n),   c the `level` quantile of U.
    The price of not estimating Omega is a heavier-tailed limit (sqrt(45.40) = 6.74 instead of 1.96),
    hence wider intervals. The `se` field holds sqrt(V_n / n), the self-normaliser, not a standard error.
    """
    y = _series(y)
    if level not in SELF_NORMALISED_CRITICAL:
        raise ValueError(f'level must be one of {sorted(SELF_NORMALISED_CRITICAL)}, got {level}')
    n = len(y)
    partial_sums = np.cumsum(y - y.mean())
    scale = np.sqrt((partial_sums ** 2).sum() / n ** 2 / n)
    half = np.sqrt(SELF_NORMALISED_CRITICAL[level]) * scale
    estimate = y.mean()
    return Interval(float(estimate), float(scale), float(estimate - half), float(estimate + half))


def influence_ci(estimate, psi, method='self_norm', k=None, level=0.95):
    """Interval for any estimate that is, to first order, an average: estimate - theta ~ mean(psi_t).

    `psi` is the chronological influence series of the estimate (mean zero by construction): for the
    mean, psi_t = Y_t - Y_bar; for the mean within a market state, see states.py. This lets HAC and
    self-normalisation serve estimators other than Y_bar, with the same formulas:
        'hac':       estimate +/- z sqrt(Omega_hat(psi) / n), with k as in hac_ci (None, int or 'andrews');
        'self_norm': estimate +/- sqrt(c V_n / n), V_n from the partial sums of psi, as in self_normalised_ci.
    With psi = y - y.mean() both reproduce hac_ci and self_normalised_ci exactly.
    """
    psi = _series(psi)
    n = len(psi)
    if method == 'hac':
        if k is None:
            k = newey_west_lag(n)
        elif isinstance(k, str):
            if k != 'andrews':
                raise ValueError(f"k must be an integer, None or 'andrews', got {k!r}")
            k = andrews_lag(psi)
        return _normal_interval(estimate, np.sqrt(long_run_variance(psi, k) / n), level)
    if method == 'self_norm':
        if level not in SELF_NORMALISED_CRITICAL:
            raise ValueError(f'level must be one of {sorted(SELF_NORMALISED_CRITICAL)}, got {level}')
        partial_sums = np.cumsum(psi - psi.mean())
        scale = np.sqrt((partial_sums ** 2).sum() / n ** 2 / n)
        half = np.sqrt(SELF_NORMALISED_CRITICAL[level]) * scale
        return Interval(float(estimate), float(scale), float(estimate - half), float(estimate + half))
    raise ValueError(f"method must be 'hac' or 'self_norm', got {method!r}")
