"""Confidence intervals for theta* = E[Y_t] from the series Y_1, ..., Y_n (statement, Section 2.2).

In code: ci = hac_ci(out.y, k=4); ci.low, ci.high, ci.width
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

    `k` is the number of lags; None uses newey_west_lag(n). The bandwidth should be fixed
    before looking at the results, like the other Part 0 choices.
    """
    y = _series(y)
    if k is None:
        k = newey_west_lag(len(y))
    return _normal_interval(y.mean(), np.sqrt(long_run_variance(y, k) / len(y)), level)
