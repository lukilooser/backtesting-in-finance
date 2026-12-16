"""Level 1.5 simulator, the report's Level 2 (VAR features, long-short books, mean-variance score): exact theta and Omega, checked by
hand on small cases and against simulation."""
import math

import numpy as np
import pytest
from coverage import methods
from coverage_var import coverage_var
from simulate_var import VARParams, simulate_var_y

# A 4-feature VAR whose features feed into each other, so Phi is not diagonal.
CROSS = VARParams(n_stocks=20, n_baseline=2, n_additional=2, baseline_loadings=(0.003, -0.002),
                  additional_loadings=(0.004, 0.003), corr_zb=0.3,
                  transition=((0.8, 0, 0.1, 0), (0, 0.5, 0, 0), (0, 0, 0.9, 0), (0.1, 0, 0, 0.6)))


def test_two_stocks_by_hand():
    """N = 2, no baseline signal, independent features. Investor 0 holds nothing; investor 1 holds
    w_1 = -w_2 = g beta_z (z_1 - z_2) / 2 with g = 2 sqrt(pi) / (2 beta_z) for gross 2. With
    D = (z_1 - z_2) / sqrt(2) ~ N(0, 1) (an AR(1) with coefficient phi) and c = g beta_z = sqrt(pi):
    Y_t = a D_t^2 + c sigma D_t e_t,  a = c beta_z - gamma sigma^2 c^2 / 2, so theta = a,
    gamma_0 = 2 a^2 + c^2 sigma^2, gamma_k = 2 a^2 phi^(2k), Omega = c^2 sigma^2 + 2 a^2 (1 + phi^2) / (1 - phi^2)."""
    phi, beta_z, sigma = 0.8, 0.01, 0.07
    p = VARParams(n_stocks=2, feature_ar=phi, baseline_loadings=(0.0,), additional_loadings=(beta_z,), idio_vol=sigma)
    c = math.sqrt(math.pi)
    a = c * beta_z - sigma ** 2 * c ** 2 / 2
    assert p.scales[0] == 0                                    # the baseline book is empty
    assert p.theta == pytest.approx(a, rel=1e-12)
    assert p.autocovariance(0) == pytest.approx(2 * a ** 2 + c ** 2 * sigma ** 2, rel=1e-12)
    assert p.autocovariance(3) == pytest.approx(2 * a ** 2 * phi ** 6, rel=1e-12)
    assert p.long_run_variance == pytest.approx(c ** 2 * sigma ** 2 + 2 * a ** 2 * (1 + phi ** 2) / (1 - phi ** 2), rel=1e-12)


@pytest.mark.parametrize('corr', [0.0, 0.5])
def test_theta_by_hand_for_one_feature_each(corr):
    """The risk penalties have the same mean for both books (same gross), so theta is the gain in
    expected return: gross sqrt(pi/2) sqrt(1 - 1/N) (sd_1 - sd_0), with sd_k the sd of investor k's
    prediction: sd_0 = |beta_b + corr beta_z|, sd_1^2 = beta_b^2 + 2 corr beta_b beta_z + beta_z^2."""
    p = VARParams(corr_zb=corr)
    bb, bz, n = 0.003, 0.004, 300
    sd0, sd1 = abs(bb + corr * bz), math.sqrt(bb ** 2 + 2 * corr * bb * bz + bz ** 2)
    assert p.theta == pytest.approx(2 * math.sqrt(math.pi / 2) * math.sqrt(1 - 1 / n) * (sd1 - sd0), rel=1e-12)


def test_overlap_with_the_baseline_lowers_the_value_of_z():
    thetas = [VARParams(corr_zb=c).theta for c in (0.0, 0.5, 0.9)]
    assert thetas[0] > thetas[1] > thetas[2] > 0


def test_closed_form_omega_equals_the_sum_of_autocovariances():
    truncated = CROSS.autocovariance(0) + 2 * sum(CROSS.autocovariance(k) for k in range(1, 400))
    assert CROSS.long_run_variance == pytest.approx(truncated, rel=1e-10)


def test_scalar_dynamics_give_autocovariances_in_phi_squared():
    p = VARParams(feature_ar=0.7, corr_zb=0.5)
    quadratic = p.autocovariance(1) / 0.7 ** 2
    assert p.autocovariance(4) == pytest.approx(quadratic * 0.7 ** 8, rel=1e-12)


def test_exact_moments_match_simulation():
    n, reps = 100, 4000
    y = simulate_var_y(CROSS, n, reps, seed=0)
    means = y.mean(axis=1)
    assert y.mean() == pytest.approx(CROSS.theta, abs=4 * means.std() / math.sqrt(reps))
    assert y.var() == pytest.approx(CROSS.autocovariance(0), rel=0.03)
    # n Var(Ybar) for a finite n is sum_{|k| < n} (1 - |k|/n) gamma_k; Monte Carlo se of a variance is about 2.2% here.
    finite = CROSS.autocovariance(0) + 2 * sum((1 - k / n) * CROSS.autocovariance(k) for k in range(1, n))
    assert n * means.var() == pytest.approx(finite, rel=0.10)


def test_worthless_z_gives_identical_books():
    p = VARParams(signal_scale=0.0)
    assert p.theta == pytest.approx(0, abs=1e-15)
    assert np.abs(simulate_var_y(p, 20, 5)).max() == pytest.approx(0, abs=1e-15)


def test_log_utility_on_the_same_paths_is_close():
    mv = simulate_var_y(VARParams(), 120, 500, seed=4)
    log = simulate_var_y(VARParams(), 120, 500, seed=4, utility='log')
    assert np.corrcoef(mv.ravel(), log.ravel())[0, 1] > 0.99
    assert log.mean() == pytest.approx(mv.mean(), rel=0.03)


def test_reproducible_and_oracle_uses_the_exact_omega():
    assert np.array_equal(simulate_var_y(CROSS, 30, 3, seed=7), simulate_var_y(CROSS, 30, 3, seed=7))
    oracle = methods(CROSS, n=100)['oracle'][1](np.zeros(100))
    assert oracle.se == pytest.approx(math.sqrt(CROSS.long_run_variance / 100))


@pytest.mark.parametrize('kwargs', [{'feature_ar': 1.0}, {'corr_zb': 1.0}, {'baseline_loadings': (0.1, 0.2)},
                                    {'n_stocks': 1}, {'idio_vol': 0.0},
                                    {'transition': ((0.5, 0.0), (0.0, 0.5), (0.0, 0.0))}])
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        VARParams(**kwargs)


def test_coverage_study_scores_every_method_once():
    table = coverage_var(VARParams(n_stocks=20), n=60, n_rep=40)
    assert 'boot_rule' in set(table.method) and not table.method.str.match(r'boot_L\d').any()
    assert {'naive', 'hac_andrews', 'ewc_df8', 'self_norm', 'oracle'} <= set(table.method)
    assert table.method.is_unique and table.coverage.between(0, 1).all()


def test_invalid_utility_is_rejected():
    with pytest.raises(ValueError):
        simulate_var_y(utility='exp')
