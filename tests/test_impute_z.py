"""Stock-level predictor for the outside data: impute Z from B (impute_z.py) and the non-linear Z-B link of synthetic.py."""
from dataclasses import replace

import numpy as np
import pytest
from config import Settings
from impute_z import MLP, LinearImputer, imputed_predictor, training_rows
from pipeline import by_month, run
from synthetic import PanelParams, simulate_panel

SMALL = replace(Settings(), preview_start=201001, preview_end=201412, window=24, validation_months=6)


def small_panel(**changes):
    params = PanelParams(n_stocks=60, start=200801, end=201412, **changes)
    return simulate_panel(params, seed=1)


def r_squared(pred, z):
    return 1 - np.mean((pred - z) ** 2) / np.var(z)


# --- synthetic.py: corr_zb_nonlinear -------------------------------------------------------------------

def test_nonlinear_link_is_invisible_to_correlation():
    """z = c h(b) + sqrt(1 - c^2) z0: uncorrelated with b, correlated c with h(b) = (b^2 - 1)/sqrt(2)."""
    params = PanelParams(n_stocks=400, corr_zb_nonlinear=0.8, missing_additional=0.0)
    panel, _, _ = simulate_panel(params, seed=0)
    b, z = panel.b1.to_numpy(), panel.z1.to_numpy()
    assert abs(np.corrcoef(b, z)[0, 1]) < 0.03
    assert np.corrcoef((b ** 2 - 1) / np.sqrt(2), z)[0, 1] == pytest.approx(0.8, abs=0.03)
    assert z.var() == pytest.approx(1.0, abs=0.08)


def test_nonlinear_link_leaves_baseline_features_unchanged():
    plain, baseline, _ = small_panel()
    linked, _, _ = small_panel(corr_zb_nonlinear=0.5)
    np.testing.assert_array_equal(plain[baseline].to_numpy(), linked[baseline].to_numpy())
    assert not np.allclose(plain.z1.fillna(0), linked.z1.fillna(0))


def test_nonlinear_link_must_be_a_correlation():
    with pytest.raises(ValueError):
        PanelParams(corr_zb_nonlinear=1.5)


# --- the imputation models ------------------------------------------------------------------------------

def test_linear_imputer_recovers_coefficients_and_skips_missing_targets():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 3))
    z = np.column_stack([1 + x @ [2.0, -1.0, 0.5], -x[:, 0]])
    z_missing = z.copy()
    z_missing[rng.random(z.shape) < 0.3] = np.nan
    model = LinearImputer().fit(x, z_missing)
    np.testing.assert_allclose(model.coef_[:, 0], [1, 2, -1, 0.5], atol=1e-10)
    np.testing.assert_allclose(model.predict(x), z, atol=1e-10)


def test_mlp_learns_what_a_linear_model_cannot():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6000, 2))
    z = ((x[:, 0] ** 2 - 1) + 0.3 * rng.normal(size=6000))[:, None]
    fit, test = slice(0, 5000), slice(5000, None)
    mlp = MLP(seed=0).fit(x[fit], z[fit])
    linear = LinearImputer().fit(x[fit], z[fit])
    assert r_squared(mlp.predict(x[test]), z[test]) > 0.85
    assert r_squared(linear.predict(x[test]), z[test]) < 0.05


def test_mlp_ignores_missing_targets_and_is_reproducible():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3000, 2))
    z = np.column_stack([x[:, 0] ** 2, x[:, 1]])
    z[rng.random(z.shape) < 0.4] = np.nan
    first, second = MLP(seed=3, epochs=5).fit(x, z), MLP(seed=3, epochs=5).fit(x, z)
    assert np.isfinite(first.predict(x)).all()
    np.testing.assert_array_equal(first.predict(x), second.predict(x))


def test_mlp_gradients_match_finite_differences():
    rng = np.random.default_rng(4)
    x, z = rng.normal(size=(20, 3)), rng.normal(size=(20, 2))
    z[0, 1] = np.nan
    mlp = MLP(hidden=(4,), weight_decay=0.01, seed=0)
    mlp.w_ = [rng.normal(size=(3, 4)), rng.normal(size=(4, 2))]
    mlp.b_ = [rng.normal(size=4), rng.normal(size=2)]
    seen = np.isfinite(z)

    def objective():
        penalty = mlp.weight_decay * sum((w ** 2).sum() for w in mlp.w_)
        return mlp._loss(x, z, seen) + penalty

    analytic = mlp._gradients(x, z, seen)
    for param, grad in zip(mlp.w_ + mlp.b_, analytic, strict=True):
        for index in [(0,) * param.ndim, tuple(s - 1 for s in param.shape)]:
            saved = param[index]
            param[index] = saved + 1e-6
            up = objective()
            param[index] = saved - 1e-6
            down = objective()
            param[index] = saved
            assert grad[index] == pytest.approx((up - down) / 2e-6, rel=1e-4, abs=1e-8)


# --- the predictor f_t ----------------------------------------------------------------------------------

class Recorder(LinearImputer):
    """Linear imputer that remembers how many rows it was fitted on."""

    def fit(self, x, z):
        self.rows = len(x)
        return super().fit(x, z)


class TrueZ:
    """'Imputes' the true Z values (as stored in the panel): f should then reproduce Y_t."""

    def __init__(self, values):
        self.values = values

    def fit(self, x, z):
        return self

    def predict(self, x):
        return self.values


def test_imputation_model_is_fitted_on_the_preview_stock_months_only():
    panel, baseline, additional = small_panel()
    model = Recorder()
    f = imputed_predictor(panel, baseline, additional, SMALL, model)
    assert model.rows == 60 * SMALL.preview_months
    assert f.index[0] == 201001 and f.index[-1] == SMALL.preview_end
    assert np.isfinite(f.to_numpy()).all()


def test_perfect_imputation_reproduces_y():
    """With Z_hat = Z the imputed book is the true book, so f_t = Y_t on the evaluation dates (except the
    first one, whose turnover counts holdings that the preview-only run does not have)."""
    panel, baseline, additional = small_panel()
    panel = panel.sort_values(['yyyymm', 'permno']).reset_index(drop=True)
    y = run(by_month(panel, baseline, additional), SMALL).y.to_numpy()
    f = imputed_predictor(panel, baseline, additional, SMALL, TrueZ(panel[additional].to_numpy()))
    np.testing.assert_allclose(f.to_numpy()[-len(y) + 1:], y[1:], rtol=1e-10, atol=1e-14)


def test_training_rows_mark_missing_z():
    panel, baseline, additional = small_panel()
    x_b, z, preview = training_rows(panel, baseline, additional, SMALL)
    assert x_b.shape == (len(panel), len(baseline))
    np.testing.assert_array_equal(np.isnan(z), panel[additional].isna().to_numpy())
    assert preview.sum() == 60 * SMALL.preview_months
