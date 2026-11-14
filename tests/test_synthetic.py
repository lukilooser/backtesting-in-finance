"""Synthetic panel: schema, reproducibility, and the statistical properties of each knob."""
import dataclasses

import numpy as np
import pytest
from synthetic import RETURN_FLOOR, PanelParams, simulate_panel


def test_schema_matches_the_real_panel(small_params):
    panel, baseline, additional = simulate_panel(small_params, seed=0)
    assert list(panel.columns) == (['permno', 'yyyymm', 'date'] + baseline + additional
                                   + ['target_date', 'target_ret_1m'])
    assert len(panel) == 40 * 120
    assert not panel.duplicated(['permno', 'yyyymm']).any()
    assert (panel.target_date > panel.date).all()
    # Target date is the end of the month after the formation month.
    assert ((panel.target_date.dt.to_period('M') - panel.date.dt.to_period('M')).apply(lambda d: d.n) == 1).all()
    assert panel.target_ret_1m.notna().all() and panel[baseline].notna().all().all()


def test_same_seed_same_panel_other_seed_differs(small_params):
    a = simulate_panel(small_params, seed=1)[0]
    assert a.equals(simulate_panel(small_params, seed=1)[0])
    assert not a.equals(simulate_panel(small_params, seed=2)[0])


def test_signal_scale_changes_only_returns(small_params):
    """Common random numbers: knobs on the return equation leave the features untouched."""
    panel, b, z = simulate_panel(small_params, seed=0)
    null = simulate_panel(dataclasses.replace(small_params, signal_scale=0.0), seed=0)[0]
    assert null[b + z].equals(panel[b + z])
    assert not np.allclose(null.target_ret_1m, panel.target_ret_1m)


def test_loadings_are_padded_and_scaled():
    p = PanelParams(n_baseline=3, n_additional=4, baseline_loadings=(1, 2), additional_loadings=(3,),
                    signal_scale=0.5)
    np.testing.assert_array_equal(p.loadings(), [1, 2, 0, 1.5, 0, 0, 0])


def test_return_equation_without_noise():
    """With all noise switched off, returns equal beta * market_mean + lambda' x exactly."""
    p = PanelParams(n_stocks=5, start=200001, end=200006, calm_vol=0, volatile_vol=0, idio_vol=0,
                    beta_low=1, beta_high=1, missing_additional=0)
    panel, b, z = simulate_panel(p, seed=0)
    expected = p.market_mean + panel[b + z].to_numpy() @ p.loadings()
    np.testing.assert_allclose(panel.target_ret_1m, expected)


def test_signal_vol_zero_reproduces_constant_loadings(small_params):
    """s = 0 ignores signal_ar; s > 0 changes the returns only (common random numbers)."""
    panel, b, z = simulate_panel(small_params, seed=0)
    assert simulate_panel(dataclasses.replace(small_params, signal_ar=0.3), seed=0)[0].equals(panel)
    varying = simulate_panel(dataclasses.replace(small_params, signal_vol=1.0), seed=0)[0]
    assert varying[b + z].equals(panel[b + z])
    assert not np.allclose(varying.target_ret_1m, panel.target_ret_1m)


def test_time_varying_payoff_of_z():
    """Without noise, r - mu - lambda_b' b = (1 + s u_t) lambda_z' z (only Z's payoff varies): recover
    u_t and check it is a stationary N(0, 1) AR(1) with coefficient signal_ar (3600 months;
    tolerances are about 3 standard errors)."""
    s, rho = 0.5, 0.9
    p = PanelParams(n_stocks=1, start=180001, end=209912, calm_vol=0, volatile_vol=0, idio_vol=0,
                    beta_low=1, beta_high=1, missing_additional=0, signal_vol=s, signal_ar=rho)
    panel, b, z = simulate_panel(p, seed=4)
    lam = p.loadings()
    base = panel[b].to_numpy() @ lam[:p.n_baseline]
    payoff_z = panel[z].to_numpy() @ lam[p.n_baseline:]
    u = (((panel.target_ret_1m.to_numpy() - p.market_mean - base) / payoff_z) - 1) / s
    assert abs(u.mean()) < 0.25 and u.std() == pytest.approx(1, rel=0.1)
    assert np.corrcoef(u[1:], u[:-1])[0, 1] == pytest.approx(rho, abs=0.03)


@pytest.fixture(scope='module')
def long_panel():
    """Long, wide panel for statistical checks (tolerances are several standard errors)."""
    p = PanelParams(n_stocks=300, start=190001, end=199912, missing_additional=0.0, corr_zb=0.6)
    return simulate_panel(p, seed=11)[0]


def test_features_are_stationary_ar1(long_panel):
    x = long_panel.pivot(index='yyyymm', columns='permno', values='b1').to_numpy()
    assert abs(x.mean()) < 0.03 and abs(x.std() - 1) < 0.02
    assert np.corrcoef(x[1:].ravel(), x[:-1].ravel())[0, 1] == pytest.approx(0.9, abs=0.01)


def test_corr_zb_pairs_each_z_with_one_b(long_panel):
    assert long_panel.z1.corr(long_panel.b1) == pytest.approx(0.6, abs=0.02)
    assert long_panel.z6.corr(long_panel.b1) == pytest.approx(0.6, abs=0.02)  # 6th z pairs with b1 (5 b's)
    assert abs(long_panel.z2.corr(long_panel.b1)) < 0.02
    assert long_panel.z1.std() == pytest.approx(1, abs=0.02)


def test_missing_share_of_additional_features():
    p = PanelParams(n_stocks=100, start=200001, end=200912, missing_additional=0.15)
    panel, b, z = simulate_panel(p, seed=0)
    assert panel[z].isna().mean().mean() == pytest.approx(0.15, abs=0.01)
    assert not panel[b].isna().any().any()


def test_ols_recovers_loadings(long_panel):
    p = PanelParams(corr_zb=0.6)
    b, z = p.baseline, p.additional
    y = long_panel.target_ret_1m - long_panel.groupby('yyyymm').target_ret_1m.transform('mean')
    coef = np.linalg.lstsq(long_panel[b + z].to_numpy(), y.to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(coef, p.loadings(), atol=5e-4)


def market_returns(seed, **kwargs):
    """Market return series alone: one stock with beta 1 and no other terms."""
    p = PanelParams(n_stocks=1, start=180001, end=209912, idio_vol=0, beta_low=1, beta_high=1,
                    baseline_loadings=(), additional_loadings=(), **kwargs)
    return simulate_panel(p, seed)[0].target_ret_1m.to_numpy()


def test_market_mean_and_variance():
    m = market_returns(3)
    assert m.mean() == pytest.approx(0.006, abs=0.003)
    assert m.std() == pytest.approx(np.sqrt(0.2 * 0.07 ** 2 + 0.8 * 0.035 ** 2), rel=0.05)


def test_market_ar():
    m = market_returns(3, market_ar=0.3)
    assert np.corrcoef(m[1:], m[:-1])[0, 1] == pytest.approx(0.3, abs=0.05)


def test_persistent_regimes_create_volatility_clustering():
    def clustering(m):
        s = (m - m.mean()) ** 2
        return np.corrcoef(s[1:], s[:-1])[0, 1]
    assert abs(clustering(market_returns(3, volatile_stay=0.2))) < 0.05      # i.i.d. regimes
    assert clustering(market_returns(3, volatile_stay=0.95)) > 0.1


def test_heavy_tails_keep_unit_variance_and_floor_returns():
    p = PanelParams(n_stocks=500, start=190001, end=199912, tail_df=3, calm_vol=0, volatile_vol=0,
                    market_mean=0, baseline_loadings=(), additional_loadings=(), idio_vol=0.5)
    r = simulate_panel(p, seed=0)[0].target_ret_1m
    assert r.min() >= RETURN_FLOOR
    assert (r == RETURN_FLOOR).any()   # with sd 0.5 and t3 shocks the floor binds
    assert r.kurt() > 3


@pytest.mark.parametrize('kwargs', [
    {'baseline_loadings': (1,) * 6}, {'additional_loadings': (1,) * 9},
    {'corr_zb': 1.5}, {'tail_df': 2}, {'start': 199513}, {'end': 199412},
    {'feature_ar': 1.0}, {'market_ar': -1.0}, {'missing_additional': 1.0},
    {'p_volatile': 0.6, 'volatile_stay': 0.0}, {'p_volatile': 0.0}, {'n_stocks': 0},
    {'idio_vol': -0.1}, {'beta_low': 2.0}, {'signal_vol': -0.5}, {'signal_ar': 1.0},
])
def test_invalid_params_are_rejected(kwargs):
    with pytest.raises(ValueError):
        PanelParams(**kwargs)
