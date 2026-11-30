"""Confidence intervals for theta* = E[Y_t] from the series Y_1, ..., Y_n (statement, Sections 2.2, 3.1).

In code: ci = hac_ci(out.y, k=4); ci.low, ci.high, ci.width
         ci = hac_ci(out.y, k='andrews')            (bandwidth chosen from the data, Andrews 1991)
         ci = bootstrap_ci(out.y, block_length=6)   (studentised stationary block bootstrap)
         ci = self_normalised_ci(out.y)             (self-normalisation: no bandwidth, no blocks)
         ci = ewc_ci(out.y, df=8)                   (EWC; df='auto' chooses the number of cosine terms)
         ci = ewc_ci(out.y, df=8, level=0.90, sided='lower')   (one-sided: [low, +inf))
Every method returns an Interval, so simulation studies can treat all methods the same way.

One-sided lower bounds (sided='lower'): the bound below which theta* lies with probability 1 - level,
the question "does Z have value?" asks. For every method it is the lower end of the two-sided interval
at level 2 level - 1 (a one-sided 95% bound is the lower end of a two-sided 90% interval), so each
method keeps its own critical value; the upper end is +inf.
"""
import math
from functools import cache
from statistics import NormalDist
from typing import NamedTuple

import numpy as np

SIDES = ('two', 'lower')


class Interval(NamedTuple):
    """Point estimate, its standard error and the interval [low, high]; high = +inf for a one-sided
    lower bound (sided='lower')."""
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


def two_sided_level(level, sided='two'):
    """The two-sided level whose interval has the requested lower bound: `level` itself for sided='two',
    2 level - 1 for a one-sided lower bound (which needs level > 0.5)."""
    if sided not in SIDES:
        raise ValueError(f'sided must be one of {SIDES}, got {sided!r}')
    if not 0 < level < 1 or (sided == 'lower' and level <= 0.5):
        raise ValueError(f'level must be in ({"0.5" if sided == "lower" else "0"}, 1), got {level}')
    return level if sided == 'two' else 2 * level - 1


def _interval(estimate, se, half, sided):
    """[estimate - half, estimate + half], or [estimate - half, +inf) for a one-sided lower bound."""
    high = estimate + half if sided == 'two' else math.inf
    return Interval(float(estimate), float(se), float(estimate - half), float(high))


def _normal_interval(estimate, se, level, sided='two'):
    """estimate +/- z se, with z the (1 + level) / 2 quantile of N(0, 1) (1.96 for level 0.95); for a
    one-sided lower bound, z is the `level` quantile (1.645 for 0.95)."""
    z = NormalDist().inv_cdf((1 + two_sided_level(level, sided)) / 2)
    return _interval(estimate, se, z * se, sided)


def naive_ci(y, level=0.95, sided='two'):
    """Ordinary CLT interval Y_bar +/- z s_Y / sqrt(n), valid if the Y_t are i.i.d. (Section 2.2.1).

    s_Y is the sample standard deviation with 1 / (n - 1). Serial dependence is ignored.
    """
    y = _series(y)
    return _normal_interval(y.mean(), y.std(ddof=1) / np.sqrt(len(y)), level, sided)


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


def known_variance_ci(y, omega, level=0.95, sided='two'):
    """Benchmark interval Y_bar +/- z sqrt(omega / n) with the TRUE long-run variance omega.

    Only possible in simulations. Comparing it with hac_ci separates the error due to estimating
    Omega from the error of the normal approximation itself.
    """
    y = _series(y)
    if omega < 0:
        raise ValueError(f'omega must be non-negative, got {omega}')
    return _normal_interval(y.mean(), np.sqrt(omega / len(y)), level, sided)


def hac_ci(y, k=None, level=0.95, sided='two'):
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
    return _normal_interval(y.mean(), np.sqrt(long_run_variance(y, k) / len(y)), level, sided)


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


def bootstrap_ci(y, block_length=None, k=None, n_boot=999, level=0.95, seed=0, sided='two'):
    """Studentised stationary block bootstrap interval for theta* (statement, Section 3.1.2).

    Draws n_boot stationary-bootstrap resamples of y with mean block length `block_length` (None uses
    rule_block_length(n)). In each one, recomputes the mean and its HAC standard error with the same
    bandwidth k as hac_ci (None uses newey_west_lag(n)), and forms T* = (Y*_bar - Y_bar) / se*.
    With se the HAC standard error of y and q* the quantiles of T*, the interval is
        [Y_bar - q*_{(1 + level)/2} se,  Y_bar - q*_{(1 - level)/2} se].
    The bootstrap quantiles replace the N(0, 1) ones of hac_ci: they reflect the skewness of Y_t and
    the error made in estimating Omega, so the interval need not be symmetric around Y_bar.
    The same seed gives the same resampling indices for every series (common random numbers).
    A one-sided lower bound (sided='lower') is Y_bar - q*_{level} se, with the upper end at +inf.
    """
    y = _series(y)
    n = len(y)
    block_length = rule_block_length(n) if block_length is None else block_length
    k = newey_west_lag(n) if k is None else k
    if not block_length >= 1:
        raise ValueError(f'block_length must be at least 1, got {block_length}')
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError(f'n_boot must be a positive integer, got {n_boot}')
    two_sided_level(level, sided)                      # checks level and sided

    estimate, se = y.mean(), np.sqrt(long_run_variance(y, k) / n)
    if se == 0:
        return _interval(estimate, 0.0, 0.0, sided)
    resamples = y[stationary_indices(n, block_length, n_boot, np.random.default_rng(seed))]
    means = resamples.mean(axis=1)
    se_boot = np.sqrt(_long_run_variances(resamples - means[:, None], k) / n)
    with np.errstate(divide='ignore', invalid='ignore'):
        t_stats = (means - estimate) / se_boot
    t_stats = t_stats[np.isfinite(t_stats)]  # a constant resample has se* = 0
    if not len(t_stats):
        raise ValueError('every bootstrap resample is constant')
    if sided == 'lower':
        return _interval(estimate, se, float(np.quantile(t_stats, level)) * se, sided)
    q_low, q_high = np.quantile(t_stats, [(1 - level) / 2, (1 + level) / 2])
    return Interval(float(estimate), float(se), float(estimate - q_high * se), float(estimate - q_low * se))


# Quantiles of U = W(1)^2 / int_0^1 (W(r) - r W(1))^2 dr, W a standard Brownian motion. 0.90, 0.95, 0.99:
# Lobato (2001), Table 1 (Shao 2010). 0.60 and 0.80, needed for one-sided 80% and 90% bounds and for the
# confidence-level study of boundaries.py: simulated (400 000 paths of 2000 steps, rescaled by the 0.3%
# discretisation gap seen at the tabulated levels; an independent run by Brandon gave 14.97 at 0.80 before
# rescaling, with 28.24, 45.35 and 99.56 at the tabulated levels). All are checked by simulation in
# tests/test_inference.py and tests/test_one_sided.py.
SELF_NORMALISED_CRITICAL = {0.60: 5.62, 0.80: 15.00, 0.90: 28.31, 0.95: 45.40, 0.99: 99.76}


def self_normalised_ci(y, level=0.95, sided='two'):
    """Self-normalised interval for theta* (Shao 2010; statement, Section 3.1.3). No bandwidth, no blocks.

    Instead of estimating Omega, divides by a statistic built from the partial sums of the demeaned series,
        V_n = (1/n^2) sum_{t=1}^n S_t^2,    S_t = sum_{j<=t} (Y_j - Y_bar),
    which is proportional to Omega in the limit, so Omega cancels: n (Y_bar - theta*)^2 / V_n tends to U,
    a law free of Omega whose quantiles are tabulated (45.40 at 95%). The interval is
        Y_bar +/- sqrt(c V_n / n),   c the `level` quantile of U.
    The price of not estimating Omega is a heavier-tailed limit (sqrt(45.40) = 6.74 instead of 1.96),
    hence wider intervals. The `se` field holds sqrt(V_n / n), the self-normaliser, not a standard error.
    W(1) is symmetric, so the one-sided bound at `level` uses the U quantile at 2 level - 1: one-sided
    levels 0.80, 0.90, 0.95, 0.975 and 0.995 are available (multipliers 2.37, 3.87, 5.32, 6.74, 9.99).
    """
    y = _series(y)
    two_level = round(two_sided_level(level, sided), 10)
    if two_level not in SELF_NORMALISED_CRITICAL:
        allowed = sorted(SELF_NORMALISED_CRITICAL) if sided == 'two' else sorted(
            round((1 + c) / 2, 4) for c in SELF_NORMALISED_CRITICAL)
        raise ValueError(f'level must be one of {allowed} for sided={sided!r}, got {level}')
    n = len(y)
    partial_sums = np.cumsum(y - y.mean())
    scale = np.sqrt((partial_sums ** 2).sum() / n ** 2 / n)
    half = np.sqrt(SELF_NORMALISED_CRITICAL[two_level]) * scale
    return _interval(y.mean(), scale, half, sided)


def t_two_sided_probability(t, df):
    """P(|T| <= t) for T Student-t with an integer number of degrees of freedom df >= 1.

    Exact finite series (Abramowitz and Stegun 1964, 26.7.3-4) with theta = arctan(t / sqrt(df)):
        df odd:  (2 / pi) [theta + sin(theta) (c + 2/3 c^3 + ... + 2*4*..*(df-3) / (3*5*..*(df-2)) c^(df-2))]
        df even: sin(theta) [1 + 1/2 c^2 + ... + 1*3*..*(df-3) / (2*4*..*(df-2)) c^(df-2)],   c = cos(theta)
    (for df = 1 the odd series is empty). Used instead of scipy, which the environment does not have.
    """
    if not isinstance(df, (int, np.integer)) or df < 1:
        raise ValueError(f'df must be a positive integer, got {df}')
    if t < 0:
        raise ValueError(f't must be non-negative, got {t}')
    theta = math.atan(t / math.sqrt(df))
    c2 = math.cos(theta) ** 2
    if df % 2:
        term, total = math.cos(theta), 0.0
        for j in range(3, df + 1, 2):          # terms c, 2/3 c^3, ...: df // 2 of them
            total += term
            term *= (j - 1) / j * c2
        return 2 / math.pi * (theta + math.sin(theta) * total)
    term, total = 1.0, 0.0
    for j in range(2, df + 1, 2):              # terms 1, 1/2 c^2, ...: df / 2 of them
        total += term
        term *= (j - 1) / j * c2
    return math.sin(theta) * total


def t_critical_value(level, df):
    """The (1 + level) / 2 quantile of Student-t with df degrees of freedom (2.160 for 0.95 and df = 13)."""
    if not 0 < level < 1:
        raise ValueError(f'level must be in (0, 1), got {level}')
    low, high = 0.0, 2.0
    while t_two_sided_probability(high, df) < level:
        high *= 2
    for _ in range(100):                       # bisection: the probability increases with t
        mid = (low + high) / 2
        low, high = (mid, high) if t_two_sided_probability(mid, df) < level else (low, mid)
    return (low + high) / 2


def ewc_df(n):
    """Rule-of-thumb degrees of freedom round(0.4 n^(2/3)) of the EWC interval (Lazarus, Lewis, Stock
    and Watson 2018): 13 for n = 180."""
    if n < 2:
        raise ValueError('need at least 2 observations')
    return min(max(1, round(0.4 * n ** (2 / 3))), n - 1)


def ewc_long_run_variance(y, df):
    """Equal-weighted cosine (EWC) estimate of Omega: the average of Lambda_j^2, j = 1..df, with
        Lambda_j = sqrt(2 / n) sum_t cos(pi j (t - 1/2) / n) (Y_t - Y_bar),   t = 1..n.
    Each Lambda_j is the series' component at the low frequency pi j / n, where the spectral density
    is about Omega / (2 pi): for a Gaussian i.i.d. series the Lambda_j are independent N(0, Omega)
    and independent of Y_bar, so df Omega_hat / Omega is chi-square with df degrees of freedom.
    df = n - 1 gives the sample variance with divisor n - 1 (the cosines are orthonormal).
    """
    y = _series(y)
    n = len(y)
    if not isinstance(df, (int, np.integer)) or not 1 <= df < n:
        raise ValueError(f'df must be an integer with 1 <= df < n = {n}, got {df}')
    t = np.arange(1, n + 1)
    basis = np.sqrt(2 / n) * np.cos(np.pi * np.arange(1, df + 1)[:, None] * (t - 0.5) / n)
    return float(np.mean((basis @ (y - y.mean())) ** 2))


def ewc_ci(y, df=None, level=0.95, sided='two'):
    """EWC interval Y_bar +/- t_df sqrt(Omega_ewc / n) (Lazarus, Lewis, Stock and Watson 2018).

    Unlike hac_ci, the critical value is that of Student-t with df degrees of freedom, not N(0, 1):
    it accounts for the noise of the variance estimate, which only df low frequencies inform. Small df
    uses only the lowest frequencies (less bias under persistence, a noisier estimate, a larger
    critical value). `df` None uses ewc_df(n); 'auto' chooses it from the data with ewc_auto_df; like k,
    the rule should be fixed in Part 0.
    """
    y = _series(y)
    n = len(y)
    if isinstance(df, str):
        if df != 'auto':
            raise ValueError(f"df must be an integer, None or 'auto', got {df!r}")
        df = ewc_auto_df(y, level=level)
    df = ewc_df(n) if df is None else df
    se = math.sqrt(ewc_long_run_variance(y, df) / n)
    half = t_critical_value(two_sided_level(level, sided), df) * se
    return _interval(y.mean(), se, half, sided)


@cache
def _t_critical_cached(level, df):
    return t_critical_value(level, df)


# Grid of AR(1) coefficients for the Whittle fit of ewc_auto_df.
_WHITTLE_RHOS = np.linspace(-0.9, 0.995, 400)


def ewc_auto_df(y, level=0.95, budget=0.01, pilot_power=0.8, df_min=4, df_max=None):
    """Data-driven number of cosine terms for EWC: the largest df whose predicted coverage loss is at
    most `budget` (1 point by default).

    1. Pilot: the m = round(n^pilot_power) lowest cosine coefficients Lambda_j (63 of them for n = 180)
       estimate the spectrum near frequency 0, E[Lambda_j^2] ~ S(pi j / n), S(0) = Omega. An
       AR(1) spectrum S(w) = s^2 / (1 - 2 rho cos w + rho^2) is fitted to them by Whittle likelihood.
       Fitting on low frequencies only, rather than on the lag-1 autocorrelation, lets slowly decaying
       dependence show up as a steep spectrum near 0.
    2. Bias: averaging the df lowest terms gives Omega_hat / Omega ~ (1/df) sum_j S(pi j / n) / S(0) = B(df) < 1
       under positive dependence; more terms, more bias, but a smaller t critical value.
    3. Choice: the coverage of the EWC interval is then P(|T_df| <= t_df sqrt(B(df))), T_df Student-t;
       df grows from df_min while it stays at least level - budget. df_max defaults to n // 2.
    No dependence gives df_max (a near-naive interval), strong dependence few terms. A tuning rule like
    k or L: fix it in Part 0. Level 1-2 results: notes, Section "EWC with a data-driven df".
    """
    y = _series(y)
    n = len(y)
    df_max = n // 2 if df_max is None else min(df_max, n - 1)
    if not 1 <= df_min <= df_max:
        raise ValueError(f'need 1 <= df_min <= df_max, got {df_min} and {df_max} for n = {n}')
    if not 0 < budget < level:
        raise ValueError(f'budget must lie in (0, level), got {budget}')
    m = min(n - 1, max(df_min + 1, round(n ** pilot_power)))
    t = np.arange(1, n + 1)
    basis = np.sqrt(2 / n) * np.cos(np.pi * np.arange(1, m + 1)[:, None] * (t - 0.5) / n)
    power = (basis @ (y - y.mean())) ** 2
    if not power.any():
        return df_max                                  # constant series: nothing to correct
    frequencies = np.pi * np.arange(1, m + 1) / n
    rhos = _WHITTLE_RHOS[:, None]
    shape = 1 - 2 * rhos * np.cos(frequencies)[None, :] + rhos ** 2
    whittle = np.log((power[None, :] * shape).mean(axis=1)) - np.log(shape).mean(axis=1)
    rho = float(_WHITTLE_RHOS[np.argmin(whittle)])

    ratio = (1 - rho) ** 2 / (1 - 2 * rho * np.cos(np.pi * np.arange(1, df_max + 1) / n) + rho ** 2)
    bias = np.cumsum(ratio) / np.arange(1, df_max + 1)
    chosen = df_min
    for df in range(df_min, df_max + 1):
        crit = _t_critical_cached(level, df) * math.sqrt(bias[df - 1])
        if t_two_sided_probability(crit, df) < level - budget:
            break
        chosen = df
    return chosen


def influence_ci(estimate, psi, method='self_norm', k=None, level=0.95, sided='two'):
    """Interval for any estimate that is, to first order, an average: estimate - theta ~ mean(psi_t).

    `psi` is the chronological influence series of the estimate (mean zero by construction): for the
    mean, psi_t = Y_t - Y_bar; for the mean within a market state, see states.py. This lets HAC and
    self-normalisation serve estimators other than Y_bar, with the same formulas:
        'hac':       estimate +/- z sqrt(Omega_hat(psi) / n), with k as in hac_ci (None, int or 'andrews');
        'self_norm': estimate +/- sqrt(c V_n / n), V_n from the partial sums of psi, as in self_normalised_ci.
    With psi = y - y.mean() both reproduce hac_ci and self_normalised_ci exactly, two- or one-sided.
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
        return _normal_interval(estimate, np.sqrt(long_run_variance(psi, k) / n), level, sided)
    if method == 'self_norm':
        two_level = round(two_sided_level(level, sided), 10)
        if two_level not in SELF_NORMALISED_CRITICAL:
            raise ValueError(f'level {level} is not tabulated for the self-normalised interval (sided={sided!r})')
        partial_sums = np.cumsum(psi - psi.mean())
        scale = np.sqrt((partial_sums ** 2).sum() / n ** 2 / n)
        return _interval(estimate, scale, np.sqrt(SELF_NORMALISED_CRITICAL[two_level]) * scale, sided)
    raise ValueError(f"method must be 'hac' or 'self_norm', got {method!r}")
