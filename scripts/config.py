"""All design choices of the pipeline and of the inference, fixed before looking at real results.

Code takes a `Settings` object instead of reading constants, so a simulation can change one choice with
`dataclasses.replace(Settings(), window=20)`. The defaults are the choices of the pre-registered final run:
do not change them.
"""
from dataclasses import asdict, dataclass

import numpy as np

UTILITIES = ('log', 'exp')
CONFIDENCE_LEVELS = (0.90, 0.95, 0.99)   # two-sided levels with a known self-normalised critical value
ONE_SIDED_LEVELS = (0.80, 0.90, 0.95, 0.975, 0.995)
IMPUTERS = ('mlp', 'linear')             # impute_z.MLP and impute_z.LinearImputer
FEATURE_SCALES = ('unit_variance', 'half')
TARGETS = ('excess', 'raw')
BOOKS = ('rank', 'top_bottom')


def _months_between(start, end):
    """Number of months from yyyymm `start` to yyyymm `end`, both included."""
    return (end // 100 - start // 100) * 12 + (end % 100 - start % 100) + 1


@dataclass(frozen=True)
class Settings:
    # Preview [a, b] (formation months yyyymm, both included) and rolling training window in months.
    # The evaluation dates are a + window, ..., b.
    """Every choice of the pipeline and of the inference; Settings() gives the final run."""
    preview_start: int = 200001
    preview_end: int = 201912
    window: int = 60

    # Ridge penalties to try. Inside each fit the penalty is chosen on the last validation_months of the
    # training window, so nothing from date t or later is used.
    alphas: tuple = tuple(np.logspace(-3, 2, 11))
    validation_months: int = 12

    # One-way cost per unit of traded weight, in basis points.
    cost_bps: float = 10.0

    # 'log': log(1 + q); 'exp': -exp(-eta q). eta has no default so that it is always chosen explicitly.
    utility: str = 'log'
    eta: float | None = None

    # A feature is dropped if less than this share of its values is present over the preview.
    min_feature_coverage: float = 0.10

    # Main bound: EWC with ewc_terms cosine terms, one-sided at level `confidence`. Z is bought only if this
    # bound is above 0; the other intervals are robustness checks (decision.read_grid).
    ewc_terms: int = 8
    confidence: float = 0.90
    sided: str = 'lower'    # 'lower' for [low, +inf), 'two' for two-sided intervals

    # Outside data (secondary analysis): Z is imputed from B by a small network fitted on the preview only,
    # and the interval is self-normalised PPI++. The linear imputation is reported as a check.
    outside_model: str = 'mlp'
    outside_hidden: tuple = (64, 64)
    outside_seed: int = 0
    outside_robustness: str = 'linear'

    # Options for the exploratory pipeline variants (scripts/ta_variants.py). The defaults are the final run.
    feature_scale: str = 'unit_variance'   # or 'half': ranks mapped onto [-0.5, 0.5]
    target: str = 'excess'                 # or 'raw': the return without removing the monthly mean
    book: str = 'rank'                     # or 'top_bottom': equal weights on the extreme book_fraction
    book_fraction: float = 0.2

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
        if not 0 <= self.min_feature_coverage < 1:
            raise ValueError(f'min_feature_coverage must lie in [0, 1), got {self.min_feature_coverage}')
        if not isinstance(self.ewc_terms, (int, np.integer)) or self.ewc_terms < 1:
            raise ValueError(f'ewc_terms must be a positive integer, got {self.ewc_terms}')
        if self.sided not in ('two', 'lower'):
            raise ValueError(f"sided must be 'two' or 'lower', got {self.sided!r}")
        allowed = CONFIDENCE_LEVELS if self.sided == 'two' else ONE_SIDED_LEVELS
        if self.confidence not in allowed:
            raise ValueError(f'confidence must be one of {allowed} for sided={self.sided!r}, got {self.confidence}')
        for name in ('outside_model', 'outside_robustness'):
            if getattr(self, name) not in IMPUTERS:
                raise ValueError(f'{name} must be one of {IMPUTERS}, got {getattr(self, name)!r}')
        if not self.outside_hidden or any(int(h) != h or h < 1 for h in self.outside_hidden):
            raise ValueError(f'outside_hidden must be positive layer sizes, got {self.outside_hidden}')
        for name, allowed_values in [('feature_scale', FEATURE_SCALES), ('target', TARGETS), ('book', BOOKS)]:
            if getattr(self, name) not in allowed_values:
                raise ValueError(f'{name} must be one of {allowed_values}, got {getattr(self, name)!r}')
        if not 0 < self.book_fraction <= 0.5:
            raise ValueError(f'book_fraction must lie in (0, 0.5], got {self.book_fraction}')
        # Plain floats and ints, so that the settings round-trip through JSON.
        object.__setattr__(self, 'alphas', tuple(float(a) for a in self.alphas))
        object.__setattr__(self, 'outside_hidden', tuple(int(h) for h in self.outside_hidden))

    @property
    def two_sided_level(self):
        """Level of the two-sided interval whose lower end is the main bound (0.80 for a one-sided 90%
        bound). The two-sided reports (market states, influential dates, outside data) use it."""
        return self.confidence if self.sided == 'two' else round(2 * self.confidence - 1, 10)

    @property
    def preview_months(self):
        return _months_between(self.preview_start, self.preview_end)

    @property
    def n_eval(self):
        """Number of evaluation dates, n = b - a + 1 - window."""
        return self.preview_months - self.window

    def to_dict(self):
        return asdict(self)
