"""Coverage of the state-conditional intervals on series with a known theta(s)."""
import numpy as np
import pytest
from coverage_states import DESIGNS, DIFFERENCE, coverage_states, run_study, true_values
from simulate_xy import XYParams, simulate_xy


def test_true_values():
    p = XYParams(r2=0.3)
    shift = p.sigma * np.sqrt(0.3) * np.sqrt(2 / np.pi)
    assert true_values(p) == pytest.approx({'low': p.theta - shift, 'high': p.theta + shift, DIFFERENCE: 2 * shift})
    assert true_values(XYParams(r2=0.0))[DIFFERENCE] == 0
    with pytest.raises(ValueError):
        true_values(XYParams(r2=0.3, nonlinear=0.5))


def test_true_values_match_long_simulated_averages():
    p = XYParams(r2=0.3, x_ar=0.0)
    y, x = simulate_xy(p, n=2000, m=1, n_series=200, seed=1)
    y, high = y[:, 1:], x[:, 1:, 0] > 0
    assert y[high].mean() == pytest.approx(true_values(p)['high'], abs=2e-4)
    assert y[~high].mean() == pytest.approx(true_values(p)['low'], abs=2e-4)


def test_output_format():
    table = coverage_states(XYParams(r2=0.3), n=40, n_rep=10)
    assert len(table) == 3 * 3
    assert set(table.target) == {'low', 'high', DIFFERENCE}
    assert ((table.coverage >= 0) & (table.coverage <= 1)).all()
    out = run_study({'a': DESIGNS['no_effect']}, sample_sizes=(30, 40), n_rep=5)
    assert len(out) == 2 * 9


def test_self_normalised_difference_is_calibrated_and_declares_effects():
    # State redrawn every month, n = 180: the self-normalised interval for theta(high) - theta(low)
    # covers about 95%; with no effect it declares one about 5% of the time, with an effect almost always.
    effect = coverage_states(DESIGNS['effect_fast_state'], n=180, n_rep=1000, seed=2, level=0.95).set_index(['method', 'target'])
    null = coverage_states(DESIGNS['no_effect'], n=180, n_rep=1000, seed=2, level=0.95).set_index(['method', 'target'])
    assert effect.coverage['self_norm', DIFFERENCE] == pytest.approx(0.95, abs=0.025)
    assert effect.excludes_zero['self_norm', DIFFERENCE] > 0.9
    assert null.excludes_zero['self_norm', DIFFERENCE] == pytest.approx(0.05, abs=0.025)


def test_persistent_state_makes_hac_overconfident():
    # x_ar = 0.9: theta(s) is estimated from few long spells; HAC with the rule k under-covers more
    # than self-normalisation.
    table = coverage_states(DESIGNS['effect'], n=100, n_rep=1000, seed=3, level=0.95).set_index(['method', 'target'])
    assert table.coverage['self_norm', DIFFERENCE] > table.coverage['hac_rule', DIFFERENCE] + 0.03
