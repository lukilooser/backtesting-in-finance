"""Design choices for the rolling pipeline, fixed before looking at preview results.

`Settings()` holds the agreed defaults (Part 0). Code takes a `Settings` object as an argument
instead of reading module constants, so simulations can sweep choices with
`dataclasses.replace(Settings(), window=20)` without editing this file.
On real data, change the defaults here only by group decision, never after seeing results.
"""
from dataclasses import asdict, dataclass

import numpy as np

UTILITIES = ('log', 'exp')
CONFIDENCE_LEVELS = (0.90, 0.95, 0.99)   # the levels tabulated for the self-normalised interval
ONE_SIDED_LEVELS = (0.80, 0.90, 0.95, 0.975, 0.995)   # the same, for one-sided lower bounds
IMPUTERS = ('mlp', 'linear')             # impute_z.MLP and impute_z.LinearImputer
FEATURE_SCALES = ('unit_variance', 'half')   # pipeline.rank_normalise
TARGETS = ('excess', 'raw')                  # training target of pipeline.by_month
BOOKS = ('rank', 'top_bottom')               # pipeline.portfolio
TUNINGS = ('mse', 'book', 'rank_ic')         # how pipeline.fit picks the ridge penalty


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

    # Data rule (Part 0, confirmed 18 November 2026): a feature is dropped, in either group, if fewer than
    # min_feature_coverage of its values over the preview months are present. It looks at the features
    # only, never at returns or Y_t.
    min_feature_coverage: float = 0.10

    # Inference (Part 0, confirmed 18 November 2026; level and sidedness amended by the group on 30 November
    # 2026, as suggested by the tutors): the main interval is EWC with ewc_terms cosine terms, reported as a
    # one-sided lower bound at level `confidence`; "Z has value" only if that bound is above 0. The other
    # intervals (self-normalised, HAC Andrews, block bootstrap, naive) are robustness checks, read with the
    # grid of decision.read_grid. A one-sided 90% bound is the lower end of a two-sided 80% interval.
    ewc_terms: int = 8
    confidence: float = 0.90

    # 'lower' (one-sided lower bounds [low, +inf); `confidence` must be one of ONE_SIDED_LEVELS) or 'two'
    # (two-sided intervals, the rule confirmed on 18 November; `confidence` in CONFIDENCE_LEVELS).
    sided: str = 'lower'

    # Outside data (Part 0 point 16, fixed by Victor on 23 November 2026): a secondary analysis that never
    # replaces the main interval. The predictor is f_t of impute_z.imputed_predictor: Z imputed from B by
    # impute_z.MLP(hidden=outside_hidden, seed=outside_seed), fitted on the preview stock-months only, then
    # traded on every month. The interval is self-normalised PPI++ (outside_data.ppi_plus_ci with
    # self_normalised=True; lambda clipped to [0, 1]). The outside dates are all months before the preview
    # where both feature groups have data. outside_robustness is the imputation reported as a check.
    outside_model: str = 'mlp'
    outside_hidden: tuple = (64, 64)
    outside_seed: int = 0
    outside_robustness: str = 'linear'

    # Pipeline variants, added on 4 December 2026 for the exploratory variants suggested by the tutors after
    # the final run (scripts/ta_variants.py). The defaults ARE the Part 0 pipeline of the final run; never
    # change them. feature_scale: 'unit_variance' (centred ranks times sqrt(12)) or 'half' (ranks mapped
    # onto [-0.5, 0.5], the largest value at +0.5). target: 'excess' (next-month return minus the month's
    # cross-sectional mean) or 'raw'. book: 'rank' (rank-weighted long-short on every stock) or
    # 'top_bottom' (equal weights, long the top book_fraction of predictions, short the bottom one).
    feature_scale: str = 'unit_variance'
    target: str = 'excess'
    book: str = 'rank'
    book_fraction: float = 0.2

    # How the ridge penalty is chosen on the validation months, added on 7 December 2026 for the exploratory
    # tuning variants (scripts/tuning_variants.py). The default 'mse' IS the Part 0 pipeline of the final
    # run; never change it. 'mse': smallest mean squared error of the predicted training target. 'book':
    # largest mean gross return of the month's book (portfolio) built from the predictions. 'rank_ic':
    # largest mean Spearman correlation between the predictions and the month's returns.
    tuning: str = 'mse'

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
        for name, allowed_values in [('feature_scale', FEATURE_SCALES), ('target', TARGETS), ('book', BOOKS),
                                     ('tuning', TUNINGS)]:
            if getattr(self, name) not in allowed_values:
                raise ValueError(f'{name} must be one of {allowed_values}, got {getattr(self, name)!r}')
        if not 0 < self.book_fraction <= 0.5:
            raise ValueError(f'book_fraction must lie in (0, 0.5], got {self.book_fraction}')
        # Store alphas as plain floats (and layer sizes as a tuple of ints) so the settings serialise
        # cleanly to JSON and round-trip.
        object.__setattr__(self, 'alphas', tuple(float(a) for a in self.alphas))
        object.__setattr__(self, 'outside_hidden', tuple(int(h) for h in self.outside_hidden))

    @property
    def two_sided_level(self):
        """The two-sided level whose interval has the Part 0 lower bound: `confidence` for sided='two',
        2 confidence - 1 for one-sided bounds (0.80 for the one-sided 90% rule). Two-sided reports such as
        the market states, the influential dates and Part 4 use it, so their lower ends match the rule."""
        return self.confidence if self.sided == 'two' else round(2 * self.confidence - 1, 10)

    @property
    def preview_months(self):
        return _months_between(self.preview_start, self.preview_end)

    @property
    def n_eval(self):
        """Number of evaluation dates n = b - a + 1 - l."""
        return self.preview_months - self.window

    def to_dict(self):
        return asdict(self)
