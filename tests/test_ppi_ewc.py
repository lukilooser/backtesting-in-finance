"""PPI and PPI++ with the EWC variance on aligned clocks (outside_data, ewc_terms=df)."""
import numpy as np
import pytest
from inference import ewc_ci, t_critical_value
from outside_data import ppi_ci, ppi_lambda, ppi_plus_ci


def _timeline(n=120, m=300, seed=0, rho=0.8):
    """y NaN on the m outside dates then finite on the n preview dates; f correlated with Y_t."""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(n + m)
    y = 0.5 + rho * f + np.sqrt(1 - rho ** 2) * rng.standard_normal(n + m)
    y[:m] = np.nan
    return y, f


def test_lambda_zero_gives_back_ewc_on_the_preview():
    y, f = _timeline()
    preview = y[np.isfinite(y)]
    for df in (4, 8, 12):
        ours, reference = ppi_ci(y, f, lam=0.0, ewc_terms=df), ewc_ci(preview, df=df)
        assert ours.estimate == pytest.approx(reference.estimate)
        assert (ours.low, ours.high, ours.se) == pytest.approx((reference.low, reference.high, reference.se))


def test_half_width_uses_the_student_critical_value():
    y, f = _timeline()
    ci = ppi_ci(y, f, lam=1.0, ewc_terms=8)
    assert ci.width / 2 == pytest.approx(t_critical_value(0.95, 8) * ci.se)
    assert ci.estimate == pytest.approx(ppi_ci(y, f, lam=1.0).estimate)


def test_ppi_plus_passes_the_terms_and_shrinks_with_a_good_predictor():
    y, f = _timeline(rho=0.9)
    plain = ewc_ci(y[np.isfinite(y)], df=8)
    tuned = ppi_plus_ci(y, f, ewc_terms=8)
    assert tuned.estimate == pytest.approx(ppi_ci(y, f, lam=ppi_lambda(y, f)).estimate)
    assert tuned.width < plain.width


def test_rejects_both_variances_and_too_many_terms():
    y, f = _timeline(n=30, m=10)
    with pytest.raises(ValueError, match='either'):
        ppi_ci(y, f, self_normalised=True, ewc_terms=8)
    with pytest.raises(ValueError, match='ewc_terms'):
        ppi_ci(y, f, ewc_terms=10)
    with pytest.raises(ValueError, match='ewc_terms'):
        ppi_ci(y, f, ewc_terms=0)


def test_covers_about_95_percent_on_iid_data():
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(400):
        f = rng.standard_normal(380)
        y = 0.7 * f + np.sqrt(1 - 0.49) * rng.standard_normal(380)
        y[:200] = np.nan
        ci = ppi_ci(y, f, lam=1.0, ewc_terms=8)
        hits += ci.low <= 0.0 <= ci.high
    assert 0.91 <= hits / 400 <= 0.98
