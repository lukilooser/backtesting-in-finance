"""Boundary studies (scripts/boundaries.py): the shortcuts behind the power curves and the mde, at the
Part 0 rule (one-sided 90% lower bound)."""
import math
from statistics import NormalDist

import numpy as np
import pytest
from boundaries import (
    METHODS,
    bounds,
    buy_rate,
    dependence_study,
    expected_power,
    mde,
    preview_study,
    summarise,
)
from simulate_y import YParams, simulate_y


def test_every_bound_moves_with_the_data():
    """Location equivariance: the estimates and lower bounds for y + c are those for y plus c. This is
    what lets one stored series with mean theta give the buy rate at every true mean."""
    y = simulate_y(YParams(theta=0.0), 120, 5, seed=1)
    before, after = bounds(y, 1e-4), bounds(y + 0.003, 1e-4)
    for name in METHODS:
        assert np.allclose(after[name], before[name] + 0.003, atol=1e-12)


def test_mde_is_the_theta_bought_with_the_target_probability():
    low = np.random.default_rng(0).normal(-1.0, 0.5, 10_000)
    assert buy_rate(low, mde(low)) == pytest.approx(0.80, abs=1e-3)
    assert buy_rate(low, 0.0) == (low > 0).mean()
    # From series with mean theta: shifting theta and the effect together changes nothing.
    assert buy_rate(low + 0.3, 0.5, theta=0.3) == buy_rate(low, 0.5)
    assert mde(low + 0.3, theta=0.3) == pytest.approx(mde(low))


def test_naive_mde_on_iid_normal_series_matches_the_formula():
    """For i.i.d. normal Y_t the one-sided 90% naive bound buys when Y_bar - 1.28 s / sqrt(n) > 0, so the
    true mean bought 80% of the time is about (1.28 + 0.84) sigma / sqrt(n)."""
    n, sigma = 100, 0.01
    p = YParams(theta=0.0, sigma=sigma, phi=0.0, vol_ratio=1.0, tail_df=None)
    low = bounds(simulate_y(p, n, 4000, seed=2), p.long_run_variance)['naive'][1]
    z = NormalDist().inv_cdf
    assert mde(low) == pytest.approx((z(0.90) + z(0.80)) * sigma / math.sqrt(n), rel=0.05)


def test_expected_power_of_a_calibrated_one_sided_bound():
    assert expected_power(0.0, 1.0, 100) == pytest.approx(0.10)
    z = NormalDist().inv_cdf
    assert expected_power((z(0.90) + z(0.80)) / 10, 1.0, 100) == pytest.approx(0.80)


def test_summary_reports_every_method_relative_to_the_oracle():
    p = YParams(theta=0.0)
    table = summarise(bounds(simulate_y(p, 60, 30, seed=3), p.long_run_variance), 0.0, design='x')
    assert list(table.method) == list(METHODS)
    assert table.loc[table.method == 'oracle', 'margin_rel'].item() == pytest.approx(1.0)
    assert table.coverage.between(0, 1).all() and (table.design == 'x').all()
    assert (table.margin > 0).all()


def test_preview_and_dependence_studies_run_on_a_small_stock(tiny_stock):
    tiny_stock(['L1 iid', 'L1 full', 'L1 strong_ar'], reps=10)
    tiny_stock([f'L1 phi={phi:.2f}' for phi in (0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.9)], reps=10, n_max=180)
    tiny_stock([f'L1.5 ar={ar:g}' for ar in (0.5, 0.8, 0.9, 0.95, 0.97, 0.98)], reps=10, n_max=180)
    table, power = preview_study()
    assert {'mde', 'omega_ratio', 'margin_rel'} <= set(table.columns)
    assert power.groupby(['design', 'n', 'method']).power.is_monotonic_increasing.all()
    dep = dependence_study()
    assert set(dep.level_name) == {'Level 1', 'Level 1.5'} and dep.omega_ratio.min() >= 0.99
