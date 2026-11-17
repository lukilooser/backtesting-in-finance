"""EWC with a data-driven number of cosine terms (ewc_auto_df): adapts to the dependence, input checks."""
import numpy as np
import pytest
from coverage import coverage
from inference import ewc_auto_df, ewc_ci
from simulate_y import YParams


def ar1(phi, n, rng):
    e = rng.normal(size=n)
    y = np.empty(n)
    y[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + e[t]
    return y


def mean_df(make, reps=100, seed=0):
    rng = np.random.default_rng(seed)
    return np.mean([ewc_auto_df(make(rng)) for _ in range(reps)])


def test_no_dependence_keeps_many_terms():
    # i.i.d. data: no bias to fear, so the rule goes close to df_max = n // 2 (a near-naive interval).
    assert mean_df(lambda rng: rng.normal(size=180)) > 60
    assert ewc_auto_df(np.full(40, 2.0)) == 20                  # constant series: df_max


def test_stronger_dependence_keeps_fewer_terms():
    d0 = mean_df(lambda rng: ar1(0.0, 180, rng))
    d3 = mean_df(lambda rng: ar1(0.3, 180, rng))
    d6 = mean_df(lambda rng: ar1(0.6, 180, rng))
    assert d0 > d3 > d6 > 4


def test_slow_dependence_keeps_fewer_terms_than_its_lag_one_autocorrelation_suggests():
    """A persistent component (AR 0.97) plus noise has a lag-1 autocorrelation of about 0.32, like an
    AR(1) with phi = 0.32, but its spectrum is much steeper near 0. Fitting the low frequencies, the rule
    sees that and keeps fewer terms; a lag-1 rule (like Andrews') could not tell the two apart."""
    def slow(rng):
        u = ar1(0.97, 180, rng) * np.sqrt(1 - 0.97 ** 2)    # unit variance
        return np.sqrt(0.5) * u + rng.normal(size=180)
    assert mean_df(slow) < 0.6 * mean_df(lambda rng: ar1(0.32, 180, rng))


def test_bounds_and_budget():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = ar1(0.5, 120, rng)
        df = ewc_auto_df(y)
        assert 4 <= df <= 60
        assert ewc_auto_df(y, budget=0.03) >= df                # a looser budget allows more terms
        assert ewc_auto_df(y, df_min=6, df_max=10) in range(6, 11)


def test_auto_option_of_ewc_ci():
    y = ar1(0.6, 180, np.random.default_rng(2))
    assert ewc_ci(y, df='auto') == ewc_ci(y, df=ewc_auto_df(y))
    with pytest.raises(ValueError):
        ewc_ci(y, df='automatic')


@pytest.mark.parametrize('kwargs', [{'budget': 0.0}, {'budget': 0.96}, {'df_min': 0}, {'df_min': 50, 'df_max': 10}])
def test_invalid_arguments_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ewc_auto_df(np.random.default_rng(3).normal(size=60), **kwargs)


def test_in_the_coverage_study_with_its_average_df():
    table = coverage(YParams(phi=0.6, vol_ratio=1.0, tail_df=None), n=180, n_rep=200, seed=4, lags=()).set_index('method')
    assert 8 < table.k['ewc_auto'] < 30
    assert table.coverage['ewc_auto'] == pytest.approx(0.95, abs=0.04)
