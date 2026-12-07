"""How pipeline.fit chooses the ridge penalty (Settings.tuning): 'mse' (Part 0), 'book' and 'rank_ic'."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pipeline
import pytest
from config import TUNINGS, Settings
from synthetic import PanelParams, simulate_panel

SMALL = Settings(preview_start=199601, preview_end=200412, window=24, validation_months=6)


def _month(x, ret):
    ret = np.asarray(ret, dtype=float)
    return {'permno': np.arange(len(ret)), 'x0': np.asarray(x, dtype=float), 'ret': ret,
            'y': ret - np.nanmean(ret)}


def test_tuning_defaults_to_the_part0_criterion_and_is_validated():
    assert TUNINGS == ('mse', 'book', 'rank_ic') and Settings().tuning == 'mse'
    assert replace(Settings(), tuning='book').tuning == 'book'
    with pytest.raises(ValueError, match='tuning must be one of'):
        Settings(tuning='sharpe')


def test_spearman_is_the_correlation_of_the_ranks_and_flags_constant_predictions():
    rng = np.random.default_rng(0)
    prediction, ret = rng.standard_normal((50, 3)), rng.standard_normal(50)
    prediction[:10, 1] = 0.0                                      # ties get their average rank
    prediction[:, 2] = 1.0                                        # a constant prediction has no ranking
    expected = [pd.Series(prediction[:, a]).rank().corr(pd.Series(ret).rank()) for a in range(2)]
    out = pipeline.spearman(prediction, ret)
    np.testing.assert_allclose(out[:2], expected)
    assert np.isnan(out[2]) and np.isnan(pipeline.spearman(prediction[:1], ret[:1])).all()


def test_best_penalty_takes_the_largest_score_and_breaks_ties_upwards():
    alphas = np.array([0.1, 1.0, 10.0, 100.0])
    assert pipeline.best_penalty(alphas, [0.1, 0.3, 0.2, np.nan]) == 1.0
    assert pipeline.best_penalty(alphas, [0.3, 0.3, 0.2, 0.1]) == 1.0           # tie: the larger penalty
    assert pipeline.best_penalty(alphas, [np.nan] * 4) == 100.0                 # no score: the largest
    assert pipeline.best_penalty(alphas[::-1], [0.3, 0.3, 0.2, 0.1]) == 100.0   # grid order does not matter


def test_validation_scores_are_the_book_return_and_the_rank_correlation():
    # Two penalties: the first predicts the order of the returns, the second the reverse order.
    intercept, coef = np.zeros(2), np.array([[1.0, -1.0]])
    month = _month([[1.0], [2.0], [3.0], [4.0]], [-0.02, -0.01, 0.01, np.nan])
    book = pipeline.validation_scores([month], 'x0', intercept, coef, replace(SMALL, tuning='book'))
    # Rank book: centred ranks -1.5, -0.5, 0.5, 1.5 -> weights -0.75, -0.25, 0.25, 0.75; the stock without a
    # return earns 0, as in run().
    assert book[0] == pytest.approx(0.75 * 0.02 + 0.25 * 0.01 + 0.25 * 0.01) and book[1] == pytest.approx(-book[0])
    ic = pipeline.validation_scores([month], 'x0', intercept, coef, replace(SMALL, tuning='rank_ic'))
    np.testing.assert_allclose(ic, [1.0, -1.0])                  # only the three stocks with a return count
    with pytest.raises(ValueError, match='no score'):
        pipeline.validation_scores([month], 'x0', intercept, coef, SMALL)


def test_fit_refits_the_whole_window_with_the_penalty_of_the_best_score(monkeypatch):
    rng = np.random.default_rng(3)
    months = [_month(rng.standard_normal((20, 3)), 0.05 * rng.standard_normal(20)) for _ in range(12)]
    s = replace(SMALL, tuning='book', alphas=(0.01, 1.0, 100.0))
    monkeypatch.setattr(pipeline, 'validation_scores', lambda *args: np.array([0.0, 1.0, 0.5]))
    intercept, coef, alpha = pipeline.fit(months, 'x0', s)
    expected_c, expected_b = pipeline.ridge_path(np.vstack([m['x0'] for m in months]),
                                                 np.concatenate([m['y'] for m in months]), np.array([1.0]))
    assert alpha == 1.0 and intercept == pytest.approx(expected_c[0])
    np.testing.assert_allclose(coef, expected_b[:, 0])


def test_book_tuning_follows_the_ranking_where_the_squared_error_prefers_predicting_zero():
    """Two correlated features. In the fit months the return is x1 - 0.8 x0: least squares (tiny penalty)
    finds that direction, a huge penalty gives the X'y direction (both slopes positive), a different ranking.
    In the validation months the return has the same ranking but a tiny size, so the squared error prefers
    the huge penalty (predictions close to 0), while the book and the rank correlation prefer least squares."""
    rng = np.random.default_rng(4)
    months = []
    for i in range(12):
        x0 = rng.standard_normal(30)
        x1 = 0.9 * x0 + 0.44 * rng.standard_normal(30)
        signal = x1 - 0.8 * x0
        ret = signal + 0.1 * rng.standard_normal(30) if i < 6 else 1e-4 * signal
        months.append(_month(np.column_stack([x0, x1]), ret))
    s = replace(SMALL, validation_months=6, alphas=(1e-6, 1e3))
    assert pipeline.fit(months, 'x0', s)[2] == 1e3                                  # Part 0: squared error
    assert pipeline.fit(months, 'x0', replace(s, tuning='book'))[2] == 1e-6
    assert pipeline.fit(months, 'x0', replace(s, tuning='rank_ic'))[2] == 1e-6
    # The squared error of the validation months, by hand: the Part 0 choice is its smallest value.
    x_fit = np.vstack([m['x0'] for m in months[:6]])
    c, b = pipeline.ridge_path(x_fit, np.concatenate([m['y'] for m in months[:6]]), np.array(s.alphas))
    y_val = np.concatenate([m['y'] for m in months[6:]])
    mse = ((y_val[:, None] - c - np.vstack([m['x0'] for m in months[6:]]) @ b) ** 2).mean(axis=0)
    assert mse[1] < mse[0]


def test_the_other_criteria_run_end_to_end_and_mse_is_the_default():
    panel, b, z = simulate_panel(PanelParams(n_stocks=40, start=199301, end=200412, n_baseline=6,
                                             n_additional=4), seed=5)
    months = pipeline.by_month(panel, b, z, SMALL)
    default = pipeline.run(months, SMALL)
    pd.testing.assert_frame_equal(default, pipeline.run(months, replace(SMALL, tuning='mse')))
    for tuning in ('book', 'rank_ic'):
        out = pipeline.run(months, replace(SMALL, tuning=tuning))
        assert len(out) == len(default) and np.isfinite(out[['q0', 'q1', 'y']].to_numpy()).all()
        assert set(out.alpha0) | set(out.alpha1) <= set(SMALL.alphas)
