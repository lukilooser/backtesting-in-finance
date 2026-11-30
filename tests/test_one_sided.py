"""One-sided lower bounds (sided='lower') for every interval method: definition, constants, calibration."""
import math
from functools import partial

import numpy as np
import pytest
from inference import (
    SELF_NORMALISED_CRITICAL,
    bootstrap_ci,
    ewc_ci,
    hac_ci,
    influence_ci,
    known_variance_ci,
    naive_ci,
    self_normalised_ci,
    two_sided_level,
)
from simulate_y import YParams, simulate_y

METHODS = {
    'naive': naive_ci,
    'hac': partial(hac_ci, k=4),
    'hac_andrews': partial(hac_ci, k='andrews'),
    'ewc': partial(ewc_ci, df=8),
    'self_norm': self_normalised_ci,
    'bootstrap': partial(bootstrap_ci, n_boot=199),
    'known': partial(known_variance_ci, omega=2.0),
}
Y = simulate_y(YParams(phi=0.4), n=120, n_series=1, seed=0)[0]


def test_two_sided_level():
    assert two_sided_level(0.95) == 0.95
    assert two_sided_level(0.95, 'lower') == pytest.approx(0.90)
    assert two_sided_level(0.80, 'lower') == pytest.approx(0.60)
    for bad in [(0.95, 'upper'), (0.5, 'lower'), (0.3, 'lower'), (1.0, 'two'), (0.0, 'two')]:
        with pytest.raises(ValueError):
            two_sided_level(*bad)


@pytest.mark.parametrize('name', list(METHODS))
@pytest.mark.parametrize('level', [0.80, 0.90, 0.95])
def test_one_sided_bound_is_the_lower_end_of_the_two_sided_interval_at_2_level_minus_1(name, level):
    method = METHODS[name]
    one = method(Y, level=level, sided='lower')
    two = method(Y, level=round(2 * level - 1, 10))
    assert one.low == pytest.approx(two.low, rel=1e-12)
    assert one.high == math.inf and one.width == math.inf
    assert one.estimate == pytest.approx(Y.mean())
    assert one.low < two.high


def test_known_multipliers():
    se = naive_ci(Y).se
    assert Y.mean() - naive_ci(Y, 0.95, 'lower').low == pytest.approx(1.644854 * se, rel=1e-6)
    ewc = ewc_ci(Y, df=8, level=0.95, sided='lower')
    assert (ewc.estimate - ewc.low) / ewc.se == pytest.approx(1.8595, abs=1e-4)   # t_{0.95, 8}
    sn = self_normalised_ci(Y, 0.95, 'lower')
    assert (sn.estimate - sn.low) / sn.se == pytest.approx(math.sqrt(28.31))


def test_self_normalised_one_sided_values_match_the_brownian_limit():
    """W(1) / sqrt(int (W(r) - r W(1))^2 dr) is symmetric, so its `level` quantile is the square root of
    the U quantile at 2 level - 1. Checks the simulated 0.60 and 0.80 entries of the table."""
    rng = np.random.default_rng(7)
    draws = []
    for _ in range(8):
        w = np.cumsum(rng.standard_normal((5000, 1000)), axis=1) / np.sqrt(1000)
        bridge = w - np.arange(1, 1001) / 1000 * w[:, -1:]
        draws.append(w[:, -1] / np.sqrt((bridge ** 2).mean(axis=1)))
    t = np.concatenate(draws)
    for one_sided, u_level in [(0.80, 0.60), (0.90, 0.80), (0.95, 0.90)]:
        assert np.quantile(t, one_sided) == pytest.approx(math.sqrt(SELF_NORMALISED_CRITICAL[u_level]), rel=0.02)


def test_self_normalised_only_tabulated_one_sided_levels():
    for level in (0.80, 0.90, 0.95, 0.975, 0.995):
        self_normalised_ci(Y, level, 'lower')
    with pytest.raises(ValueError):
        self_normalised_ci(Y, 0.85, 'lower')


def test_influence_ci_one_sided_reproduces_the_mean_bounds():
    psi = Y - Y.mean()
    assert influence_ci(Y.mean(), psi, 'self_norm', level=0.90, sided='lower').low == pytest.approx(
        self_normalised_ci(Y, 0.90, 'lower').low)
    assert influence_ci(Y.mean(), psi, 'hac', k=4, level=0.90, sided='lower').low == pytest.approx(
        hac_ci(Y, 4, 0.90, 'lower').low)


@pytest.mark.parametrize('level', [0.80, 0.90, 0.95])
def test_one_sided_bounds_are_calibrated_on_iid_data(level):
    # i.i.d. normal series: the lower bound lies below the true mean `level` of the time (3 Monte Carlo se).
    ys = simulate_y(YParams(phi=0.0, vol_ratio=1.0, tail_df=None), n=120, n_series=3000, seed=1)
    theta = YParams().theta
    tolerance = 3 * math.sqrt(level * (1 - level) / 3000)
    for name in ('naive', 'ewc'):
        below = np.mean([METHODS[name](y, level=level, sided='lower').low <= theta for y in ys])
        assert below == pytest.approx(level, abs=tolerance)
