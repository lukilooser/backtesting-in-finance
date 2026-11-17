"""EWC interval (Part 3): Student-t quantiles, the cosine variance estimator, and exact coverage."""
import math
from functools import partial

import numpy as np
import pytest
from coverage import methods
from inference import (
    ewc_ci,
    ewc_df,
    ewc_long_run_variance,
    t_critical_value,
    t_two_sided_probability,
)
from simulate_y import YParams


@pytest.mark.parametrize('df, value', [(1, 12.7062), (2, 4.3027), (5, 2.5706), (12, 2.1788),
                                       (13, 2.1604), (30, 2.0423), (1000, 1.9623)])
def test_t_critical_values_match_the_tables(df, value):
    assert t_critical_value(0.95, df) == pytest.approx(value, abs=1e-4)


def test_t_probability_in_closed_form():
    # df = 1 is Cauchy, df = 2 has P(|T| <= t) = t / sqrt(2 + t^2).
    assert t_two_sided_probability(1.0, 1) == pytest.approx(0.5)
    assert t_two_sided_probability(3.0, 2) == pytest.approx(3 / math.sqrt(11))
    assert t_critical_value(0.90, 10) == pytest.approx(1.8125, abs=1e-4)


def test_t_tends_to_the_normal():
    assert t_critical_value(0.95, 100_000) == pytest.approx(1.95996, abs=1e-4)


def test_ewc_rule_of_thumb():
    assert [ewc_df(n) for n in (2, 50, 100, 180, 200)] == [1, 5, 9, 13, 14]


def test_all_frequencies_give_the_sample_variance():
    y = np.random.default_rng(0).normal(size=40)
    assert ewc_long_run_variance(y, 39) == pytest.approx(y.var(ddof=1))


def test_ewc_recovers_the_long_run_variance_of_an_ar1():
    # AR(1) with phi = 0.5 and unit shocks: Omega = 1 / (1 - phi)^2 = 4.
    rng, phi, n = np.random.default_rng(1), 0.5, 2000
    e = rng.normal(size=(200, n))
    y = np.empty_like(e)
    y[:, 0] = e[:, 0] / math.sqrt(1 - phi ** 2)
    for t in range(1, n):
        y[:, t] = phi * y[:, t - 1] + e[:, t]
    assert np.mean([ewc_long_run_variance(row, 20) for row in y]) == pytest.approx(4, rel=0.08)


def test_ewc_interval_is_exact_for_gaussian_iid_data():
    # Then the Lambda_j are independent N(0, sigma^2), independent of Y_bar: the t interval is exact.
    y = np.random.default_rng(2).normal(size=(4000, 50))
    covered = np.mean([ci.low <= 0 <= ci.high for ci in map(partial(ewc_ci, df=5), y)])
    assert covered == pytest.approx(0.95, abs=0.012)   # 3.5 Monte Carlo se


def test_ewc_interval_is_symmetric_with_the_t_multiplier():
    y = np.random.default_rng(3).normal(size=180)
    ci = ewc_ci(y)
    assert ci.estimate == pytest.approx(y.mean())
    assert ci.se == pytest.approx(math.sqrt(ewc_long_run_variance(y, 13) / 180))
    assert ci.high - ci.estimate == pytest.approx(t_critical_value(0.95, 13) * ci.se)
    assert ci.estimate - ci.low == pytest.approx(ci.high - ci.estimate)


def test_ewc_is_in_the_coverage_methods():
    compared = methods(YParams(), n=180)
    assert compared['ewc_rule'][0] == 13
    assert {'ewc_df4', 'ewc_df8'} <= set(compared)
    assert 'ewc_df8' not in methods(YParams(), n=8)


@pytest.mark.parametrize('df', [0, 40, 2.5])
def test_invalid_degrees_of_freedom_are_rejected(df):
    with pytest.raises(ValueError):
        ewc_long_run_variance(np.arange(40.0), df)


@pytest.mark.parametrize('args', [(-1.0, 3), (1.0, 0)])
def test_invalid_t_arguments_are_rejected(args):
    with pytest.raises(ValueError):
        t_two_sided_probability(*args)
