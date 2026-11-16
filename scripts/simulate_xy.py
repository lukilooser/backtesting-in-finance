"""Level 1 simulator for Part 4: Y_t on the preview only, baseline summaries X_t on every date.

In code: y, x = simulate_xy(XYParams(r2=0.5), n=180, m=300, n_series=2000, seed=0)
         ->  y (2000, n + m), NaN outside the preview;  x (2000, n + m, 1 + n_noise)

Model (statement, Section 3.2; notes, Section "Part 4"):
    X_t = (x_t, noise summaries)   each a stationary AR(1) with N(0, 1) margin and coefficient x_ar
    Y_t = theta + g(x_t) + e_t
    g(x) = c [sqrt(1 - nonlinear) x + sqrt(nonlinear) (x^2 - 1) / sqrt(2)],   c = sigma sqrt(r2)
    e_t  = the Level 1 series of simulate_y with mean 0 and sd sigma sqrt(1 - r2)
Under N(0, 1), x and (x^2 - 1) / sqrt(2) are uncorrelated with unit variance, so g has mean 0 and
variance c^2: E[Y_t] = theta, sd(Y_t) = sigma, and X_t explains a share r2 of Var(Y_t), a share
r2 (1 - nonlinear) linearly (what Lynch-Wachter can use) and r2 nonlinear through x^2 only (what only a
nonlinear predictor can use). The noise summaries are independent of Y_t: they only cost estimation.
Timeline: m - n_after outside dates, then the n preview dates, then n_after outside dates.
"""
from dataclasses import asdict, dataclass, field, replace

import numpy as np
from simulate_y import YParams, simulate_y


@dataclass(frozen=True)
class XYParams:
    # Mean (the target theta*) and standard deviation of Y_t, as in YParams.
    theta: float = 0.005
    sigma: float = 0.01

    # Share of Var(Y_t) explained by the observable x_t, and the part of it that is nonlinear (x^2).
    r2: float = 0.3
    nonlinear: float = 0.0

    # Persistence of the summaries (a market state such as volatility is persistent), and the number
    # of irrelevant summaries added next to x_t.
    x_ar: float = 0.9
    n_noise: int = 0

    # Dependence, regimes and tails of the unexplained part e_t: a YParams whose theta and sigma are
    # ignored (replaced by 0 and sigma sqrt(1 - r2)).
    noise: YParams = field(default_factory=YParams)

    def __post_init__(self):
        if self.sigma <= 0:
            raise ValueError('sigma must be positive')
        if not 0 <= self.r2 < 1:
            raise ValueError('r2 must lie in [0, 1)')
        if not 0 <= self.nonlinear <= 1:
            raise ValueError('nonlinear must lie in [0, 1]')
        if not -1 < self.x_ar < 1:
            raise ValueError('x_ar must lie in (-1, 1)')
        if not isinstance(self.n_noise, (int, np.integer)) or self.n_noise < 0:
            raise ValueError('n_noise must be a non-negative integer')

    def g(self, x):
        """Explained part g(x) of Y_t - theta, for the relevant summary x (any shape)."""
        c = self.sigma * np.sqrt(self.r2)
        return c * (np.sqrt(1 - self.nonlinear) * x + np.sqrt(self.nonlinear) * (x ** 2 - 1) / np.sqrt(2))

    def to_dict(self):
        return asdict(self)


def simulate_xy(params=None, n=180, m=300, n_series=1, seed=0, n_after=0):
    """Return (y, x): y (n_series, n + m) with NaN outside the preview, x (n_series, n + m, 1 + n_noise).

    The preview is the contiguous block of n dates preceded by m - n_after outside dates. Summaries and
    e_t draw from separate random streams, so with the same seed, designs that differ only in r2 or
    nonlinear share the same X_t and the same shocks of e_t (common random numbers).
    """
    p = XYParams() if params is None else params
    if n < 2 or m < 1 or n_series < 1:
        raise ValueError('need n >= 2 preview dates, m >= 1 outside dates and n_series >= 1')
    if not 0 <= n_after <= m:
        raise ValueError(f'n_after must lie in [0, m = {m}], got {n_after}')
    x_seq, e_seq = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(x_seq)
    total = n + m

    # Summaries: stationary AR(1) with N(0, 1) margin, started from the stationary law.
    shocks = rng.standard_normal((n_series, total, 1 + p.n_noise))
    x = np.empty_like(shocks)
    x[:, 0] = shocks[:, 0]
    for t in range(1, total):
        x[:, t] = p.x_ar * x[:, t - 1] + np.sqrt(1 - p.x_ar ** 2) * shocks[:, t]

    noise = replace(p.noise, theta=0.0, sigma=p.sigma * np.sqrt(1 - p.r2))
    e = simulate_y(noise, total, n_series, seed=int(e_seq.generate_state(1)[0]))
    y = p.theta + p.g(x[:, :, 0]) + e

    start = m - n_after
    outside = np.ones(total, dtype=bool)
    outside[start:start + n] = False
    y[:, outside] = np.nan
    return y, x
