"""Studentised stationary block bootstrap (Part 3): resampling scheme, interval, coverage study hooks."""
import numpy as np
import pytest
from coverage import DESIGNS, methods, plot_bootstrap, run_study
from inference import (
    _long_run_variances,
    bootstrap_ci,
    hac_ci,
    long_run_variance,
    newey_west_lag,
    rule_block_length,
    stationary_indices,
)
from simulate_y import YParams, simulate_y

Y = [1.0, 2.0, 4.0, 5.0]


@pytest.mark.parametrize('length', [1, 5])
def test_stationary_indices_are_blocks_with_geometric_lengths(length):
    """A new block starts with probability 1 / L at each date. A break is visible unless the new
    block happens to start exactly where the old one continues (probability 1 / n)."""
    n = 50
    idx = stationary_indices(n, length, 2000, np.random.default_rng(0))
    assert idx.shape == (2000, n) and idx.min() >= 0 and idx.max() < n
    breaks = idx[:, 1:] != (idx[:, :-1] + 1) % n
    assert breaks.mean() == pytest.approx((1 - 1 / n) / length, abs=0.005)


def test_very_long_blocks_give_rotations_of_the_series():
    idx = stationary_indices(10, 1e12, 5, np.random.default_rng(1))
    assert ((idx[:, 1:] - idx[:, :-1]) % 10 == 1).all()


def test_resampled_means_average_to_the_sample_mean():
    """The circular wrapping makes every date equally likely, so E*[Y*_bar] = Y_bar exactly."""
    y = np.random.default_rng(2).normal(size=40)
    resampled = y[stationary_indices(40, 4, 20000, np.random.default_rng(3))]
    assert resampled.mean() == pytest.approx(y.mean(), abs=0.006)


def test_vectorised_long_run_variances_match_the_scalar_formula():
    y = np.random.default_rng(4).normal(size=(3, 37))
    d = y - y.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(_long_run_variances(d, 5), [long_run_variance(row, 5) for row in y])


def test_rule_block_length():
    assert rule_block_length(180) == 6 and rule_block_length(50) == 4 and rule_block_length(2) == 1


def test_bootstrap_keeps_the_hac_estimate_and_se_and_is_reproducible():
    y = simulate_y(YParams(), n=120, seed=5)[0]
    ci, hac = bootstrap_ci(y, block_length=5, k=3), hac_ci(y, k=3)
    assert ci.estimate == hac.estimate and ci.se == pytest.approx(hac.se)
    assert ci.low < ci.estimate < ci.high
    assert bootstrap_ci(y, block_length=5, k=3) == ci              # same seed, same resamples
    assert bootstrap_ci(y, block_length=5, k=3, seed=1) != ci
    assert bootstrap_ci(y) == bootstrap_ci(y, block_length=5, k=newey_west_lag(120))


def test_bootstrap_matches_hac_for_a_long_iid_series():
    """With n large and no dependence, T* is close to N(0, 1), so the two intervals almost agree."""
    y = np.random.default_rng(6).normal(size=2000)
    assert bootstrap_ci(y).width == pytest.approx(hac_ci(y).width, rel=0.05)


def test_constant_series_gives_a_zero_width_bootstrap_interval():
    ci = bootstrap_ci(np.full(10, 0.5), block_length=2, k=2)
    assert ci.se == 0 and ci.low == ci.high == 0.5


def test_bootstrap_covers_95_percent_under_iid():
    # 500 replications: Monte Carlo se about 1 point, so +/- 3 points is a 3-se band.
    p = YParams(phi=0.0, vol_ratio=1.0, tail_df=None)
    cis = np.array([bootstrap_ci(y, n_boot=199)[2:] for y in simulate_y(p, n=100, n_series=500, seed=7)])
    assert ((cis[:, 0] <= p.theta) & (p.theta <= cis[:, 1])).mean() == pytest.approx(0.95, abs=0.03)


def test_bootstrap_repairs_part_of_the_hac_undercoverage_in_short_dependent_series():
    """phi = 0.6, n = 50: HAC underestimates Omega and covers about 82%. The blocks keep the
    dependence, so T* spreads more than N(0, 1) and the bootstrap interval is wider and covers more."""
    p = YParams(phi=0.6, vol_ratio=1.0, tail_df=None)
    ys = simulate_y(p, n=50, n_series=1000, seed=5)
    boot = np.array([bootstrap_ci(y, block_length=5, k=3, n_boot=199)[2:] for y in ys])
    hac = np.array([hac_ci(y, k=3)[2:] for y in ys])
    covered = [((ci[:, 0] <= p.theta) & (p.theta <= ci[:, 1])).mean() for ci in (boot, hac)]
    assert covered[0] > covered[1] + 0.02
    assert (boot[:, 1] - boot[:, 0]).mean() > 1.1 * (hac[:, 1] - hac[:, 0]).mean()


@pytest.mark.parametrize('kwargs', [{'block_length': 0.5}, {'block_length': np.nan}, {'n_boot': 0},
                                    {'n_boot': 10.0}, {'k': 4}, {'level': 0}, {'level': 1}, {'level': 95}])
def test_invalid_bootstrap_arguments_are_rejected(kwargs):
    with pytest.raises(ValueError):
        bootstrap_ci(Y, **kwargs)


@pytest.mark.parametrize('bad', [[1.0], [1.0, np.nan, 2.0], [[1.0, 2.0], [3.0, 4.0]]])
def test_invalid_series_are_rejected_by_the_bootstrap(bad):
    with pytest.raises(ValueError):
        bootstrap_ci(bad)


def test_bootstrap_methods_are_added_only_on_request():
    assert not any(name.startswith('boot') for name in methods(YParams(), n=180))
    with_boot = methods(YParams(), n=180, block_lengths=(2, 5))
    assert list(with_boot)[-4:] == ['boot_L2', 'boot_L5', 'boot_rule', 'oracle']
    k, rule = with_boot['boot_rule']
    assert k == 4 and rule.keywords == {'block_length': 6, 'k': 4}   # rules of thumb for n = 180


def test_bootstrap_figure_is_written(tmp_path, tiny_stock):
    tiny_stock(['L1 iid'], reps=5, n_max=30)
    results = run_study({'iid': DESIGNS['iid']}, sample_sizes=(30,), n_rep=5, block_lengths=(2, 5))
    plot_bootstrap(results, tmp_path / 'boot.pdf')
    assert (tmp_path / 'boot.pdf').stat().st_size > 0
