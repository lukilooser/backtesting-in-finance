"""Regime-dependent payoff of Z (synthetic.py, signal_regime): exact form, alignment with the market."""
import dataclasses

import numpy as np
import pytest
from synthetic import PanelParams, simulate_panel


def test_regime_knob_changes_only_the_returns(small_params):
    """Common random numbers: the knob draws nothing new, so features stay identical."""
    panel, b, z = simulate_panel(small_params, seed=0)
    linked = simulate_panel(dataclasses.replace(small_params, signal_regime=1.0), seed=0)[0]
    assert linked[b + z].equals(panel[b + z])
    assert not np.allclose(linked.target_ret_1m, panel.target_ret_1m)


@pytest.fixture(scope='module')
def noiseless():
    """50 stocks with beta 1 and no idiosyncratic noise over 600 months: each month, a cross-sectional
    regression of returns on (1, features) is exact, giving the market return (intercept) and the
    loading of z1 (slope)."""
    p = PanelParams(n_stocks=50, start=190001, end=194912, idio_vol=0.0, beta_low=1.0, beta_high=1.0,
                    missing_additional=0.0, signal_regime=1.0, calm_vol=0.02, volatile_vol=0.08)
    panel, b, z = simulate_panel(p, seed=5)
    rows = []
    for _, month in panel.groupby('yyyymm'):
        design = np.column_stack([np.ones(len(month)), month[b + z].to_numpy()])
        coef = np.linalg.lstsq(design, month.target_ret_1m.to_numpy(), rcond=None)[0]
        rows.append((coef[0], coef[1 + len(b)]))
    market, slope_z1 = np.array(rows).T
    return p, market, slope_z1


def test_payoff_of_z_is_lambda_times_one_plus_the_standardised_regime(noiseless):
    """slope = lambda_z1 (1 + v_t) with v_t = 2 in volatile months and -0.5 in calm ones (p = 0.2)."""
    p, _, slope = noiseless
    v = slope / p.additional_loadings[0] - 1
    volatile = np.isclose(v, 2.0)
    assert (volatile | np.isclose(v, -0.5)).all()
    assert volatile.mean() == pytest.approx(0.2, abs=0.05)
    assert v.mean() == pytest.approx(0.0, abs=0.15)     # E[v_t] = 0: the average payoff is unchanged


def test_z_pays_more_exactly_when_the_market_is_volatile(noiseless):
    """The regime is visible in baseline data: market moves are larger when Z pays more."""
    p, market, slope = noiseless
    volatile = slope > p.additional_loadings[0]
    big_moves = np.abs(market - p.market_mean)
    assert big_moves[volatile].std() > 2.5 * big_moves[~volatile].std()


@pytest.mark.parametrize('value', [np.inf, np.nan])
def test_non_finite_regime_link_is_rejected(value):
    with pytest.raises(ValueError):
        PanelParams(signal_regime=value)
