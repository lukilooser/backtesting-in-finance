"""Level 1: simulate the utility-difference series Y_t directly, with a known mean theta.

In code: y = simulate_y(YParams(ar=0.3), n=100, reps=2000, seed=0)   # array (reps, n)

Model (report/notes.tex, Level 1):
    Y_t = theta + e_t,   e_t = phi e_{t-1} + s_t eps_t
    s_t in {s_calm, kappa s_calm}: two-state Markov chain (volatile with stationary probability p)
    eps_t: unit-variance Student-t with tail_df degrees of freedom (None: normal)
s_calm is set so that sd(Y_t) = sd exactly. The shocks s_t eps_t are uncorrelated, so e_t has the
AR(1) autocorrelations phi^h and long-run variance sd^2 (1 + phi) / (1 - phi).
With ar = 0, vol_ratio = 1 and tail_df = None, Y_t is i.i.d. normal.
"""
from dataclasses import asdict, dataclass

import numpy as np
from synthetic import unit_shocks

BURN_IN = 200  # discarded first dates, so the AR(1) starts from (essentially) its stationary law


@dataclass(frozen=True)
class YParams:
    theta: float = 0.0          # true mean; the interval methods are location equivariant
    sd: float = 0.01            # sd of Y_t (about the pipeline's sd on the synthetic panel)
    ar: float = 0.3             # AR(1) coefficient phi
    tail_df: float | None = 5   # Student-t shocks; None for normal
    vol_ratio: float = 2.0      # kappa: volatile sd / calm sd; 1 removes the regimes
    p_volatile: float = 0.2     # stationary probability of the volatile state
    volatile_stay: float = 0.95  # P(volatile -> volatile); mean spell 1 / (1 - stay) = 20 dates

    def __post_init__(self):
        if self.sd <= 0:
            raise ValueError('sd must be positive')
        if not -1 < self.ar < 1:
            raise ValueError('ar must lie in (-1, 1)')
        if self.tail_df is not None and self.tail_df <= 2:
            raise ValueError('tail_df must exceed 2 for finite variance')
        if self.vol_ratio < 1:
            raise ValueError('vol_ratio must be at least 1')
        if not 0 < self.p_volatile < 1 or not 0 <= self.volatile_stay <= 1:
            raise ValueError('p_volatile must lie in (0, 1) and volatile_stay in [0, 1]')
        if self.calm_to_volatile > 1:
            raise ValueError('volatile_stay too low for this p_volatile')

    @property
    def calm_to_volatile(self):
        """Transition probability that keeps P(volatile) = p_volatile in the stationary law."""
        return self.p_volatile * (1 - self.volatile_stay) / (1 - self.p_volatile)

    @property
    def calm_sd(self):
        """s_calm such that Var(e_t) = E[s_t^2] / (1 - phi^2) equals sd^2."""
        mean_square = 1 - self.p_volatile + self.p_volatile * self.vol_ratio ** 2
        return self.sd * np.sqrt((1 - self.ar ** 2) / mean_square)

    @property
    def long_run_variance(self):
        """Omega = sum over all lags of Cov(Y_t, Y_t-h) = sd^2 (1 + phi) / (1 - phi)."""
        return self.sd ** 2 * (1 + self.ar) / (1 - self.ar)

    def to_dict(self):
        return asdict(self)


def simulate_y(params, n, reps=1, seed=0):
    """Array (reps, n) of independent stationary series Y_1, ..., Y_n."""
    if n < 1 or reps < 1:
        raise ValueError('n and reps must be at least 1')
    p = params
    regime_rng, shock_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    total = BURN_IN + n
    u = regime_rng.random((reps, total))
    volatile = np.empty((reps, total), dtype=bool)
    volatile[:, 0] = u[:, 0] < p.p_volatile
    for t in range(1, total):
        volatile[:, t] = u[:, t] < np.where(volatile[:, t - 1], p.volatile_stay, p.calm_to_volatile)
    shocks = np.where(volatile, p.vol_ratio, 1.0) * p.calm_sd * unit_shocks(shock_rng, (reps, total), p.tail_df)

    e = np.empty((reps, total))
    e[:, 0] = shocks[:, 0] / np.sqrt(1 - p.ar ** 2)
    for t in range(1, total):
        e[:, t] = p.ar * e[:, t - 1] + shocks[:, t]
    return p.theta + e[:, BURN_IN:]
