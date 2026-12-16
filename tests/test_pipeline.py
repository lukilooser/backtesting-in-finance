"""Rolling pipeline: building blocks, the plan's correctness tests, and no look-ahead."""
import dataclasses

import numpy as np
import pandas as pd
import pipeline
import pytest
from synthetic import simulate_panel


@pytest.fixture
def small_months(small_params):
    return pipeline.by_month(*simulate_panel(small_params, seed=0))


# --- Building blocks -------------------------------------------------------------------------------

def test_ridge_path_matches_normal_equations():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(200, 6)), rng.normal(size=200)
    alphas = np.array([1e-3, 0.1, 10.0])
    intercept, coef = pipeline.ridge_path(x, y, alphas)
    xc, yc = x - x.mean(axis=0), y - y.mean()
    for a, (c, b) in enumerate(zip(intercept, coef.T)):
        expected = np.linalg.solve(xc.T @ xc + len(y) * alphas[a] * np.eye(6), xc.T @ yc)
        np.testing.assert_allclose(b, expected, rtol=1e-10)
        assert c == pytest.approx(y.mean() - x.mean(axis=0) @ expected)


def test_penalty_is_chosen_on_the_last_months_then_refitted_on_the_whole_window():
    # The signal holds in the first 18 months and vanishes in the last 6 (the validation months), so the
    # validation error prefers the strongest shrinkage; the returned model is the refit on all 24 months.
    rng = np.random.default_rng(0)
    settings = pipeline.Settings(window=24, validation_months=6)
    beta = np.array([1.0, -0.5, 0.3])
    train = []
    for month in range(24):
        x = rng.normal(size=(50, 3))
        signal = x @ beta if month < 18 else 0.0
        train.append({'x0': x, 'y': signal + 0.1 * rng.normal(size=50)})
    intercept, coef, alpha = pipeline.fit(train, 'x0', settings)
    assert alpha == max(settings.alphas)
    x_all = np.vstack([m['x0'] for m in train])
    y_all = np.concatenate([m['y'] for m in train])
    expected_intercept, expected_coef = pipeline.ridge_path(x_all, y_all, np.array([alpha]))
    np.testing.assert_allclose(coef, expected_coef[:, 0])
    assert intercept == pytest.approx(expected_intercept[0])
    # With the signal in every month, the validation error prefers almost no shrinkage.
    for m in train[18:]:
        m['y'] = m['x0'] @ beta + 0.1 * rng.normal(size=50)
    assert pipeline.fit(train, 'x0', settings)[2] == min(settings.alphas)


def test_rank_normalise_per_month():
    panel = pd.DataFrame({'yyyymm': [1] * 4 + [2] * 3,
                          'f': [10.0, 30.0, 20.0, np.nan, 5.0, 1.0, 3.0]})
    out = pipeline.rank_normalise(panel, ['f'])['f'].to_numpy()
    # Month 1: ranks of 10, 30, 20 are 1/3, 1, 2/3; centred at 2/3 and scaled by sqrt(12). NaN -> 0.
    np.testing.assert_allclose(out[:4], np.sqrt(12) * np.array([-1 / 3, 1 / 3, 0, 0]))
    np.testing.assert_allclose(out[4:].sum(), 0, atol=1e-12)
    # Changing another month's values leaves this month untouched (no cross-month information).
    panel.loc[4:, 'f'] = [100.0, -5.0, 7.0]
    np.testing.assert_allclose(pipeline.rank_normalise(panel, ['f'])['f'].to_numpy()[:4], out[:4])


def test_portfolio_is_dollar_neutral_and_monotone():
    pred = np.array([0.3, -1.0, 2.0, 0.1, 0.0])
    w = pipeline.portfolio(pred, np.arange(5))
    assert w.sum() == pytest.approx(0) and w.abs().sum() == pytest.approx(2)
    assert w[w > 0].sum() == pytest.approx(1)
    assert list(np.argsort(w.to_numpy())) == list(np.argsort(pred))


def test_utility_functions():
    q = np.array([-0.5, 0.0, 0.1])
    np.testing.assert_allclose(pipeline.utility(q, pipeline.Settings()), np.log1p(q))
    exp = pipeline.Settings(utility='exp', eta=3.0)
    np.testing.assert_allclose(pipeline.utility(q, exp), -np.exp(-3.0 * q))
    with pytest.raises(ValueError):
        pipeline.utility(np.array([0.1, -1.0]), pipeline.Settings())


# --- Correctness tests from the project plan --------------------------------------------------------

def test_output_shape_and_dates(small_months, small_settings):
    out = pipeline.run(small_months, small_settings)
    assert len(out) == small_settings.n_eval == 84
    assert out.yyyymm.iloc[0] == 199801 and out.yyyymm.iloc[-1] == 200412  # a + l, ..., b
    assert out[['q0', 'q1', 'y']].notna().all().all()


def test_identical_models_give_zero_difference(small_months, small_settings):
    """Same features in both versions: Y_t = 0 exactly."""
    for m in small_months.values():
        m['x1'] = m['x0'].copy()
    out = pipeline.run(small_months, small_settings)
    assert (out.y == 0).all() and (out.q0 == out.q1).all()


def test_reproducible(small_params, small_settings):
    runs = [pipeline.run(pipeline.by_month(*simulate_panel(small_params, seed=4)), small_settings)
            for _ in range(2)]
    pd.testing.assert_frame_equal(*runs, check_exact=True)


@pytest.mark.parametrize('cutoff', [199801, 200006])
def test_no_look_ahead(small_params, small_settings, cutoff):
    """Scrambling every return realised after formation month `cutoff` cannot change any
    decision taken up to `cutoff`: earlier rows are identical, and at `cutoff` itself the chosen
    penalties and the turnover (a function of the weights) are identical; only Q_cutoff changes."""
    panel, b, z = simulate_panel(small_params, seed=0)
    future = panel.yyyymm >= cutoff  # rows whose target return is realised after the trade at cutoff
    scrambled = panel.copy()
    scrambled.loc[future, 'target_ret_1m'] = np.random.default_rng(1).permutation(
        panel.loc[future, 'target_ret_1m'].to_numpy()) * 3
    base = pipeline.run(pipeline.by_month(panel, b, z), small_settings)
    alt = pipeline.run(pipeline.by_month(scrambled, b, z), small_settings)

    before = base.yyyymm < cutoff
    pd.testing.assert_frame_equal(base[before], alt[before], check_exact=True)
    at = base.yyyymm == cutoff
    decisions = ['alpha0', 'alpha1', 'turnover0', 'turnover1']
    pd.testing.assert_frame_equal(base.loc[at, decisions], alt.loc[at, decisions], check_exact=True)
    assert not np.isclose(base.loc[at, 'q1'].item(), alt.loc[at, 'q1'].item())


def test_missing_month_in_preview_is_rejected(small_months, small_settings):
    del small_months[200006]
    with pytest.raises(ValueError, match='Missing months'):
        pipeline.run(small_months, small_settings)


def test_missing_returns_earn_zero_and_are_not_labels(small_params, small_settings):
    panel, b, z = simulate_panel(small_params, seed=0)
    panel.loc[panel.index % 17 == 0, 'target_ret_1m'] = np.nan
    out = pipeline.run(pipeline.by_month(panel, b, z), small_settings)
    assert out[['q0', 'q1', 'y']].notna().all().all() and (out.n_missing_ret > 0).any()


def test_costs_reduce_both_returns_by_cost_times_turnover(small_months, small_settings):
    free = pipeline.run(small_months, dataclasses.replace(small_settings, cost_bps=0))
    costly = pipeline.run(small_months, dataclasses.replace(small_settings, cost_bps=25))
    for j in (0, 1):
        np.testing.assert_allclose(free[f'q{j}'] - costly[f'q{j}'], 25e-4 * costly[f'turnover{j}'])


def test_pipeline_detects_a_strong_signal(small_params, small_settings):
    strong = dataclasses.replace(small_params, signal_scale=5.0)
    out = pipeline.run(pipeline.by_month(*simulate_panel(strong, seed=0)), small_settings)
    se = out.y.std() / np.sqrt(len(out))
    assert out.y.mean() > 3 * se


def test_feature_coverage_rule_uses_the_preview_features_only(small_params, small_settings):
    """Coverage rule: a feature nearly empty over the preview is dropped, whatever it looks like
    outside the preview and whatever the returns are."""
    panel, baseline, additional = simulate_panel(small_params, seed=0)
    in_preview = (panel.yyyymm >= small_settings.preview_start) & (panel.yyyymm <= small_settings.preview_end)
    sparse = panel.copy()
    sparse.loc[in_preview, 'z1'] = np.nan                         # empty in the preview...
    sparse.loc[in_preview & (sparse.permno % 20 == 1), 'z1'] = 1.0  # ...except 5% of the stocks
    coverage = pipeline.feature_coverage(sparse, baseline + additional, small_settings)
    assert coverage['z1'] == pytest.approx(0.05, abs=0.01)
    assert coverage['b1'] == 1.0 and coverage['z2'] == pytest.approx(0.85, abs=0.03)

    kept_b, kept_z, dropped = pipeline.select_features(sparse, baseline, additional, small_settings)
    assert kept_b == baseline and kept_z == [z for z in additional if z != 'z1']
    assert list(dropped) == ['z1']
    # Returns play no role: scrambling them leaves the selection unchanged.
    scrambled = sparse.assign(target_ret_1m=np.random.default_rng(0).normal(size=len(sparse)))
    assert pipeline.select_features(scrambled, baseline, additional, small_settings) == (kept_b, kept_z, dropped)
    # A threshold of 0 keeps everything.
    loose = dataclasses.replace(small_settings, min_feature_coverage=0.0)
    assert pipeline.select_features(sparse, baseline, additional, loose)[2] == {}


def test_feature_coverage_rule_refuses_to_empty_a_group(small_params, small_settings):
    panel, baseline, additional = simulate_panel(small_params, seed=0)
    empty = panel.assign(**{z: np.nan for z in additional})
    with pytest.raises(ValueError):
        pipeline.select_features(empty, baseline, additional, small_settings)
