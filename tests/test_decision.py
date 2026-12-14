"""Part 0 inference rules: the interval report and the reading grid."""
import numpy as np
import pandas as pd
import pytest
from config import Settings
from decision import MAIN, ROBUSTNESS, interval_report, read_grid


def table(**signs):
    """An interval_report-like table where each method has the given sign (default: contains 0)."""
    bounds = {'positive': (0.1, 0.3), 'negative': (-0.3, -0.1), 'contains 0': (-0.1, 0.2)}
    rows = []
    for method in (MAIN,) + ROBUSTNESS:
        sign = signs.get(method.replace('-', '_').replace(' ', '_').replace('(', '').replace(')', ''), 'contains 0')
        low, high = bounds[sign]
        rows.append({'method': method, 'low': low, 'high': high, 'sign': sign})
    return pd.DataFrame(rows)


def test_interval_report_has_the_main_interval_first_and_every_robustness_check():
    y = 0.003 + 0.01 * np.random.default_rng(0).normal(size=180)
    report = interval_report(y, Settings())
    assert list(report.method) == [MAIN, *ROBUSTNESS]
    assert list(report.role) == ['main'] + ['robustness'] * 4
    assert np.allclose(report.estimate, y.mean())
    assert (report.low < report.high).all()
    assert set(report.sign) <= {'positive', 'negative', 'contains 0'}


def test_the_level_is_applied():
    y = 0.01 * np.random.default_rng(1).normal(size=180)
    wide = interval_report(y, Settings(sided="two", confidence=0.99)).set_index('method').width
    narrow = interval_report(y, Settings(sided="two", confidence=0.95)).set_index('method').width
    assert (wide > narrow).all()


@pytest.mark.parametrize(('signs', 'conclusion'), [
    ({'EWC': 'negative'}, 'Z costs more than it brings'),
    ({m: 'positive' for m in ('EWC', 'self_normalised', 'HAC_Andrews', 'block_bootstrap', 'naive')},
     'Z has value, robustly'),
    ({'EWC': 'positive', 'self_normalised': 'positive'}, 'Z has value; both fixed-smoothing intervals agree'),
    ({'EWC': 'positive'}, 'probable value, moderate evidence'),
    ({'EWC': 'positive', 'self_normalised': 'negative'}, 'inconclusive: the fixed-smoothing intervals disagree in sign'),
    ({'naive': 'positive', 'HAC_Andrews': 'positive'}, 'value not established; the disagreement signals dependence'),
    ({}, 'no evidence of value; largest plausible value 0.20000'),
])
def test_reading_grid(signs, conclusion):
    assert read_grid(table(**signs)) == conclusion


def test_one_sided_grid_shows_a_finite_largest_plausible_value():
    # One-sided report: high = +inf, so the value shown is the mirrored upper bound 2 * estimate - low.
    t = table().assign(high=np.inf, estimate=0.05)
    assert read_grid(t) == 'no evidence of value; largest plausible value 0.20000'


def test_one_sided_largest_plausible_value_is_the_two_sided_upper_end():
    # Under the Part 0 rule (one-sided 90%) it is the upper end of the two-sided 80% EWC interval.
    from inference import ewc_ci
    y = 0.01 * np.random.default_rng(5).normal(size=180)
    settings = Settings()
    text = read_grid(interval_report(y, settings))
    two = ewc_ci(y, df=settings.ewc_terms, level=settings.two_sided_level, sided='two')
    assert text == f'no evidence of value; largest plausible value {two.high:.5f}'


def test_the_conclusion_rests_on_the_main_interval():
    # Over-confident intervals all above 0 do not make a value: the main interval decides.
    signs = {'naive': 'positive', 'HAC_Andrews': 'positive', 'block_bootstrap': 'positive'}
    assert not read_grid(table(**signs)).startswith('Z has value')


def test_one_sided_report_and_grid():
    y = 0.004 + 0.01 * np.random.default_rng(3).normal(size=180)
    report = interval_report(y, Settings(sided='lower', confidence=0.95))
    assert np.isinf(report.high).all()
    assert 'negative' not in set(report.sign)
    two = interval_report(y, Settings(sided="two", confidence=0.90)).set_index('method')
    # A one-sided 95% bound is the lower end of the two-sided 90% interval, method by method.
    assert np.allclose(report.set_index('method').low, two.low)
    assert isinstance(read_grid(report), str)


def test_part0_rule_is_the_one_sided_90_percent_ewc_bound():
    # Part 0 as amended on 30 November: the main bound is the lower end of the two-sided 80% EWC interval.
    y = 0.003 + 0.01 * np.random.default_rng(4).normal(size=180)
    main = interval_report(y, Settings()).set_index('method').loc[MAIN]
    two = interval_report(y, Settings(sided='two', confidence=0.95)).set_index('method')
    assert np.isinf(main.high)
    from inference import ewc_ci
    assert main.low == pytest.approx(ewc_ci(y, df=8, level=0.80).low)
    assert main.low > two.low[MAIN]          # less demanding than the two-sided 95% rule
