"""Design choices for the rolling pipeline, fixed before looking at preview results.

`Settings()` holds the agreed defaults (Part 0). Code takes a `Settings` object as an argument
instead of reading module constants, so simulations can sweep choices with
`dataclasses.replace(Settings(), window=20)` without editing this file.
On real data, change the defaults here only by group decision, never after seeing results.
"""
from dataclasses import asdict, dataclass

import numpy as np

UTILITIES = ('log', 'exp')


def _months_between(start, end):
    """Number of months from yyyymm `start` to yyyymm `end`, both inclusive."""
    return (end // 100 - start // 100) * 12 + (end % 100 - start % 100) + 1


@dataclass(frozen=True)
class Settings:
    # Preview window [a, b] (yyyymm of the formation month, inclusive) and rolling training
    # length l in months. Evaluation dates are a+l, ..., b, so n = (preview months) - l.
    preview_start: int = 200001
    preview_end: int = 201912
    window: int = 60

    # Ridge regression of next-month returns on rank-normalised features.
    # Penalty: (1/N) * ||y - c - X b||^2 + alpha * ||b||^2, alpha tuned inside each fit on the last
    # validation_months of the training window only (no information from date t or later).
    alphas: tuple = tuple(np.logspace(-3, 2, 11))
    validation_months: int = 12

    # One-way trading cost per unit of traded weight: C_t = cost_bps / 1e4 * sum_i |w_t,i - w_t-1,i|.
    cost_bps: float = 10.0

    # Utility applied to both net returns: 'log' -> log(1 + q); 'exp' -> -exp(-eta * q).
    # eta has no default on purpose: it must be chosen explicitly if 'exp' is used.
    utility: str = 'log'
    eta: float | None = None

    def __post_init__(self):
        for name in ('preview_start', 'preview_end'):
            month = getattr(self, name) % 100
            if not 1 <= month <= 12:
                raise ValueError(f'{name} must be yyyymm, got {getattr(self, name)}')
        if self.preview_end < self.preview_start:
            raise ValueError('preview_end is before preview_start')
        if self.validation_months < 1:
            raise ValueError('validation_months must be at least 1')
        if self.window <= self.validation_months:
            raise ValueError('The training window must be longer than the validation block')
        if self.preview_months <= self.window:
            raise ValueError('The preview must contain more months than the training window')
        if not self.alphas or min(self.alphas) <= 0:
            raise ValueError('alphas must be a non-empty set of positive penalties')
        if self.cost_bps < 0:
            raise ValueError('cost_bps must be non-negative')
        if self.utility not in UTILITIES:
            raise ValueError(f'utility must be one of {UTILITIES}, got {self.utility!r}')
        if self.utility == 'exp' and (self.eta is None or self.eta <= 0):
            raise ValueError("utility 'exp' needs a positive eta")
        if self.utility != 'exp' and self.eta is not None:
            raise ValueError("eta is only used with utility 'exp'")
        # Store alphas as plain floats so the settings serialise cleanly to JSON.
        object.__setattr__(self, 'alphas', tuple(float(a) for a in self.alphas))

    @property
    def preview_months(self):
        return _months_between(self.preview_start, self.preview_end)

    @property
    def n_eval(self):
        """Number of evaluation dates n = b - a + 1 - l."""
        return self.preview_months - self.window

    def to_dict(self):
        return asdict(self)
