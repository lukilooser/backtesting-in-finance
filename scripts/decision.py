"""Part 0 inference rules: the main interval, the robustness intervals and the reading grid, fixed in advance.

In code: table = interval_report(out.y, Settings())   ->  one row per interval, main interval first
         read_grid(table)                             ->  the conclusion, from the rules below only

Confirmed by the group on 18 November 2026 (notes, Part 0), before the final run on real data:
  * main interval: EWC with settings.ewc_terms cosine terms; "Z has value" only if its lower bound is > 0;
  * robustness checks: self-normalised, HAC with the Andrews bandwidth, block bootstrap (rule-of-thumb
    block length and HAC bandwidth), naive;
  * the conclusion rests on the main interval; the others are read with the grid of read_grid.
"""
import numpy as np
import pandas as pd
from inference import (
    bootstrap_ci,
    ewc_ci,
    hac_ci,
    naive_ci,
    newey_west_lag,
    rule_block_length,
    self_normalised_ci,
)

MAIN = 'EWC'
ROBUSTNESS = ('self-normalised', 'HAC (Andrews)', 'block bootstrap', 'naive')
# The intervals that ignore or under-estimate the long-run variance (Sections "Synthesis" of the notes).
OVERCONFIDENT = ('HAC (Andrews)', 'block bootstrap', 'naive')


def interval_report(y, settings):
    """Every Part 0 interval on the series y, as a table: method, role, estimate, low, high, width, sign.

    sign is 'positive' (interval above 0), 'negative' (below 0) or 'contains 0'. With settings.sided =
    'lower' every interval is a one-sided lower bound (high = +inf), so 'negative' cannot occur.
    """
    n = len(y)
    level, sided = settings.confidence, settings.sided
    intervals = [
        (MAIN, 'main', ewc_ci(y, df=settings.ewc_terms, level=level, sided=sided)),
        ('self-normalised', 'robustness', self_normalised_ci(y, level=level, sided=sided)),
        ('HAC (Andrews)', 'robustness', hac_ci(y, k='andrews', level=level, sided=sided)),
        ('block bootstrap', 'robustness',
         bootstrap_ci(y, block_length=rule_block_length(n), k=newey_west_lag(n), level=level, sided=sided)),
        ('naive', 'robustness', naive_ci(y, level=level, sided=sided)),
    ]
    rows = [{'method': name, 'role': role, 'estimate': ci.estimate, 'low': ci.low, 'high': ci.high,
             'width': ci.width, 'sign': _sign(ci.low, ci.high)} for name, role, ci in intervals]
    return pd.DataFrame(rows)


def _sign(low, high):
    return 'positive' if low > 0 else 'negative' if high < 0 else 'contains 0'


def read_grid(table):
    """The conclusion the Part 0 grid gives for an interval_report table (rules applied in this order).

    1. main interval below 0                      -> Z costs more (noise, turnover) than it brings
    2. every interval above 0                     -> Z has value, robustly
    3. main and self-normalised above 0           -> Z has value; both fixed-smoothing intervals agree
    4. main above 0, self-normalised contains 0   -> probable value, moderate evidence
    5. main above 0, self-normalised below 0      -> inconclusive: the fixed-smoothing intervals disagree in sign
    6. main contains 0, an over-confident interval above 0
                                                  -> value not established; the disagreement signals dependence
    7. otherwise                                  -> no evidence of value; the main upper bound is the largest
                                                     plausible value
    With one-sided lower bounds (settings.sided = 'lower') the table has high = +inf; the largest plausible
    value is then the upper bound at the same level, i.e. the upper end of the two-sided interval at level
    2L - 1: 2 * estimate - low, as the EWC interval is symmetric about the estimate. Only the number shown
    changes, never the conclusion.
    """
    sign = table.set_index('method').sign
    main, sn = sign[MAIN], sign['self-normalised']
    if main == 'negative':
        return 'Z costs more than it brings'
    if (sign == 'positive').all():
        return 'Z has value, robustly'
    if main == 'positive':
        return {'positive': 'Z has value; both fixed-smoothing intervals agree',
                'contains 0': 'probable value, moderate evidence',
                'negative': 'inconclusive: the fixed-smoothing intervals disagree in sign'}[sn]
    if any(sign[m] == 'positive' for m in OVERCONFIDENT):
        return 'value not established; the disagreement signals dependence'
    main_row = table.set_index('method').loc[MAIN]
    high = main_row.high
    if not np.isfinite(high):   # one-sided report: mirror the lower bound about the estimate
        high = 2 * main_row.estimate - main_row.low
    return f'no evidence of value; largest plausible value {high:.5f}'
