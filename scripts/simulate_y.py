"""Level 1 simulator: series Y_1, ..., Y_n with a known mean theta, to test interval methods.

In code: y = simulate_y(YParams(phi=0.5), n=180, n_series=2000, seed=0)   ->  array (2000, 180)

Model (report/notes.tex, Section "Level 1"):
    Y_t = theta + e_t,    e_t = phi e_{t-1} + s_t eps_t
    s_t = s_calm or vol_ratio * s_calm      two-state Markov chain of volatility regimes
    eps_t                                   unit-variance shocks, Student-t with tail_df d.o.f.
s_calm is set so that sd(Y_t) = sigma exactly, whatever phi and the regimes. The autocorrelations
are phi^h and the long-run variance is sigma^2 (1 + phi) / (1 - phi), both known in closed form.
phi = 0, vol_ratio = 1, tail_df = None give i.i.d. normal Y_t (statement, Section 2.2.1).
"""
from dataclasses import asdict, dataclass

import numpy as np
from synthetic import unit_shocks

# Periods simulated and discarded before Y_1, so that e_t starts from its stationary law.
BURN_IN = 100


@dataclass(frozen=True)
class YParams:
    # Mean (the target theta*) and standard deviation of Y_t. Interval methods are
    # location-scale equivariant, so these only set the units: sigma 0.01 is the sd of the
    # pipeline's Y_t on the synthetic panel.
    theta: float = 0.005
    sigma: float = 0.01

    # AR(1) coefficient of e_t: serial correlation from overlapping training windows.
    phi: float = 0.3

    # Volatility regimes: the volatile sd is vol_ratio times the calm one; the volatile state has
    # stationary probability p_volatile and stays with probability volatile_stay
    # (mean spell 1 / (1 - volatile_stay) = 20 months). vol_ratio = 1 switches the regimes off.
    vol_ratio: float = 2.0
    p_volatile: float = 0.2
    volatile_stay: float = 0.95

    # Student-t degrees of freedom of the shocks (scaled to unit variance); None gives normal
    # shocks. 5 is about the heaviest tail that keeps the finite 4 + delta moments of Section 2.2.2.
    tail_df: float | None = 5.0

    def __post_init__(self):
        if self.sigma <= 0:
            raise ValueError('sigma must be positive')
        if not -1 < self.phi < 1:
            raise ValueError('phi must lie in (-1, 1)')
        if self.vol_ratio <= 0:
            raise ValueError('vol_ratio must be positive')
        if not 0 < self.p_volatile < 1 or not 0 <= self.volatile_stay <= 1:
            raise ValueError('p_volatile must lie in (0, 1) and volatile_stay in [0, 1]')
        if self.calm_to_volatile > 1:
            raise ValueError('volatile_stay too low for this p_volatile (calm -> volatile probability > 1)')
        if self.tail_df is not None and self.tail_df <= 2:
            raise ValueError('tail_df must exceed 2 for finite variance')

    @property
    def calm_to_volatile(self):
        """Transition probability that keeps P(volatile) = p_volatile in the stationary law."""
        return self.p_volatile * (1 - self.volatile_stay) / (1 - self.p_volatile)

    @property
    def calm_scale(self):
        """s_calm such that Var(Y_t) = E[s_t^2] / (1 - phi^2) = sigma^2."""
        mean_square = (1 - self.p_volatile) + self.p_volatile * self.vol_ratio ** 2  # E[s_t^2] / s_calm^2
        return self.sigma * np.sqrt((1 - self.phi ** 2) / mean_square)

    @property
    def long_run_variance(self):
        """Omega = gamma_0 + 2 sum_h gamma_h = sigma^2 (1 + phi) / (1 - phi), since gamma_h = phi^h sigma^2."""
        return self.sigma ** 2 * (1 + self.phi) / (1 - self.phi)

    def to_dict(self):
        return asdict(self)


def volatile_regimes(params, n, n_series, rng):
    """Boolean array (n_series, n): True in the volatile state. Starts from the stationary law."""
    u = rng.random((n_series, n))
    volatile = np.empty((n_series, n), dtype=bool)
    volatile[:, 0] = u[:, 0] < params.p_volatile
    for t in range(1, n):
        stay_or_enter = np.where(volatile[:, t - 1], params.volatile_stay, params.calm_to_volatile)
        volatile[:, t] = u[:, t] < stay_or_enter
    return volatile


def simulate_y(params=None, n=180, n_series=1, seed=0):
    """Return an array (n_series, n): independent series Y_1, ..., Y_n, one per row.

    `params` defaults to YParams(). Regimes and shocks draw from separate random streams, so two
    calls with the same seed share them: e.g. phi = 0 and phi = 0.3 use the same eps_t and s_t
    (up to the rescaling of s_calm), which makes comparisons across designs much less noisy.
    """
    p = YParams() if params is None else params
    if n < 1 or n_series < 1:
        raise ValueError('n and n_series must be at least 1')
    regime_rng, shock_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    total = BURN_IN + n

    scale = p.calm_scale * np.where(volatile_regimes(p, total, n_series, regime_rng), p.vol_ratio, 1.0)
    innovations = scale * unit_shocks(shock_rng, (n_series, total), p.tail_df)  # s_t eps_t

    e = np.empty((n_series, total))
    e[:, 0] = innovations[:, 0] / np.sqrt(1 - p.phi ** 2)  # right variance; the burn-in fixes the rest
    for t in range(1, total):
        e[:, t] = p.phi * e[:, t - 1] + innovations[:, t]
    return p.theta + e[:, BURN_IN:]
