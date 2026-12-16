"""Outside-data estimators: exact identities, the i.i.d. theory they must reduce to, cross-fitting, input checks."""
import numpy as np
import pytest
from inference import hac_ci
from outside_data import (
    _hac_sum,
    cross_fit,
    linear_fit,
    lynch_wachter_ci,
    polynomial_fit,
    ppi_ci,
    ppi_lambda,
    ppi_plus_ci,
)
from simulate_xy import XYParams, simulate_xy
from simulate_y import YParams

IID = YParams(phi=0.0, vol_ratio=1.0, tail_df=None)
IID_XY = XYParams(r2=0.5, x_ar=0.0, noise=IID)


def one(params=IID_XY, n=180, m=400, seed=0, n_after=0):
    y, x = simulate_xy(params, n=n, m=m, seed=seed, n_after=n_after)
    return y[0], x[0]


def covered(ci, theta):
    return ci.low <= theta <= ci.high


# --- Exact identities ----------------------------------------------------------------------------

@pytest.mark.parametrize('n_after', [0, 150])
@pytest.mark.parametrize('k', [None, 0, 6])
def test_ppi_with_lambda_zero_is_hac_on_the_preview(n_after, k):
    y, _ = one(n_after=n_after)
    f = np.random.default_rng(1).normal(size=len(y))
    ppi, hac = ppi_ci(y, f, lam=0.0, k=k), hac_ci(y[np.isfinite(y)], k=k)
    assert ppi.estimate == pytest.approx(hac.estimate) and ppi.se == pytest.approx(hac.se)


def test_hac_sum_without_lags_is_the_sum_of_products():
    a, b = np.array([1.0, -2.0, 3.0]), np.array([0.5, 1.0, -1.0])
    assert _hac_sum(a, b, 0) == pytest.approx(0.5 - 2 - 3)
    # k = 1: weight 1/2 on the lag-1 cross-products a_t b_{t-1} + b_t a_{t-1}.
    assert _hac_sum(a, b, 1) == pytest.approx(-4.5 + 0.5 * ((-2 * 0.5 + 3 * 1.0) + (1.0 * 1 + -1.0 * -2)))


def test_lynch_wachter_is_ppi_with_in_sample_linear_predictions_and_lambda_m_over_n_plus_m():
    y, x = one()
    preview = np.isfinite(y)
    f = linear_fit(x[preview], y[preview])(x)
    lw, ppi = lynch_wachter_ci(y, x), ppi_ci(y, f, lam=400 / 580)
    assert lw.estimate == pytest.approx(ppi.estimate)


def test_ppi_estimate_by_hand():
    y = np.array([np.nan, np.nan, 1.0, 3.0])
    f = np.array([4.0, 2.0, 0.0, 2.0])
    # Y_bar = 2, f_bar_out = 3, f_bar_in = 1: theta_lam = 2 + lam * 2.
    assert ppi_ci(y, f, lam=1.0, k=0).estimate == pytest.approx(4.0)
    assert ppi_ci(y, f, lam=0.5, k=0).estimate == pytest.approx(3.0)


# --- Large-sample i.i.d. theory ------------------------------------------------------------------

def test_lynch_wachter_se_matches_the_iid_formula():
    """Var = sigma^2 [(1 - r2) / n + r2 / (n + m)]: the explained part is averaged over all dates."""
    y, x = one(n=2000, m=4000, seed=3)
    expected = IID_XY.sigma * np.sqrt(0.5 / 2000 + 0.5 / 6000)
    assert lynch_wachter_ci(y, x).se == pytest.approx(expected, rel=0.1)


def test_tuned_lambda_for_a_calibrated_predictor_tends_to_m_over_n_plus_m():
    y, x = one(n=2000, m=4000, seed=3)
    f = IID_XY.theta + IID_XY.g(x[:, 0])          # the true conditional mean
    assert ppi_lambda(y, f) == pytest.approx(4000 / 6000, abs=0.1)


def useless_predictions(size, seed):
    """Predictions on the scale of Y_t but independent of it."""
    return IID_XY.theta + IID_XY.sigma * np.random.default_rng(seed).normal(size=size)


def test_tuned_lambda_for_a_useless_predictor_is_close_to_zero():
    # lam_hat is about (m / N) times a slope with sd 1 / sqrt(n): sd 0.015 here.
    y, _ = one(n=2000, m=4000, seed=3)
    assert abs(ppi_lambda(y, useless_predictions(len(y), 4))) < 0.1


def test_clipping_stops_ppi_plus_plus_from_exploiting_cross_fitting_noise():
    """No signal: each preview block is predicted from the other blocks' Y_t, so out-of-fold
    predictions are slightly anti-correlated with the block they predict. The raw lam is then
    negative (median about -3) and would shorten the interval spuriously; clipped, it is 0 in most
    series, i.e. back to HAC."""
    ys, xs = simulate_xy(XYParams(r2=0.0, x_ar=0.0), n=180, m=400, n_series=200, seed=12)
    raw, clipped = [], []
    for y, x in zip(ys, xs):
        f = cross_fit(y, x)
        raw.append(ppi_lambda(y, f, clip=False))
        clipped.append(ppi_lambda(y, f))
    clipped = np.array(clipped)
    assert np.median(raw) < -1
    assert ((clipped >= 0) & (clipped <= 1)).all() and (clipped == 0).mean() > 0.8


def test_useless_predictor_costs_almost_nothing_with_ppi_plus_plus():
    y, _ = one(seed=5)
    hac = hac_ci(y[np.isfinite(y)])
    useless = ppi_plus_ci(y, useless_predictions(len(y), 6))
    assert useless.width == pytest.approx(hac.width, rel=0.1)


# --- Coverage and precision in small samples -----------------------------------------------------

@pytest.fixture(scope='module')
def iid_results():
    """300 series, n = 180, m = 400, r2 = 0.5, everything i.i.d.: coverage and widths per method."""
    ys, xs = simulate_xy(IID_XY, n=180, m=400, n_series=300, seed=7)
    out = {'hac': [], 'lw': [], 'ppi': [], 'ppi++': []}
    for y, x in zip(ys, xs):
        f = cross_fit(y, x)
        for name, ci in [('hac', hac_ci(y[np.isfinite(y)])), ('lw', lynch_wachter_ci(y, x)),
                         ('ppi', ppi_ci(y, f)), ('ppi++', ppi_plus_ci(y, f))]:
            out[name].append((covered(ci, IID_XY.theta), ci.width))
    return {name: np.array(rows) for name, rows in out.items()}


@pytest.mark.parametrize('method', ['hac', 'lw', 'ppi', 'ppi++'])
def test_every_method_covers_about_95_percent_under_iid(iid_results, method):
    # 300 replications: Monte Carlo se about 1.3 points, so +/- 4 points is a 3-se band.
    assert iid_results[method][:, 0].mean() == pytest.approx(0.95, abs=0.04)


def test_outside_data_narrows_the_interval_as_theory_predicts(iid_results):
    """Theory: width ratio sqrt((1 - r2) + r2 n / (n + m)) = sqrt(0.5 + 0.5 * 180 / 580) = 0.81."""
    hac = iid_results['hac'][:, 1].mean()
    assert iid_results['lw'][:, 1].mean() / hac == pytest.approx(0.81, abs=0.04)
    assert iid_results['ppi++'][:, 1].mean() / hac == pytest.approx(0.81, abs=0.05)
    assert iid_results['ppi'][:, 1].mean() < 0.95 * hac


def test_only_a_nonlinear_learner_uses_a_nonlinear_link():
    """Y depends on x^2 only: linear methods gain nothing, the polynomial learner does."""
    p = XYParams(r2=0.5, nonlinear=1.0, x_ar=0.0, noise=IID)
    ys, xs = simulate_xy(p, n=180, m=400, n_series=100, seed=8)
    hac = np.mean([hac_ci(y[np.isfinite(y)]).width for y in ys])
    lw = np.mean([lynch_wachter_ci(y, x).width for y, x in zip(ys, xs)])
    poly = np.mean([ppi_plus_ci(y, cross_fit(y, x, polynomial_fit(degree=3))).width for y, x in zip(ys, xs)])
    assert lw / hac > 0.95
    assert poly / hac < 0.9


def test_a_persistent_explained_part_is_corrected_by_the_long_history():
    """x_ar = 0.9: the preview's average of g(x_t) is a lucky draw that HAC barely sees (its
    coverage collapses); Lynch-Wachter replaces it by the long-history average and covers more."""
    p = XYParams(r2=0.5, x_ar=0.9, noise=IID)
    ys, xs = simulate_xy(p, n=180, m=400, n_series=300, seed=9)
    hac = np.mean([covered(hac_ci(y[np.isfinite(y)]), p.theta) for y in ys])
    lw = np.mean([covered(lynch_wachter_ci(y, x), p.theta) for y, x in zip(ys, xs)])
    assert lw > hac + 0.04


# --- Cross-fitting -------------------------------------------------------------------------------

def test_cross_fit_never_uses_a_preview_date_to_predict_itself():
    y, x = one(seed=10)
    f = cross_fit(y, x)
    date = np.flatnonzero(np.isfinite(y))[37]
    y2 = y.copy()
    y2[date] += 100.0
    assert cross_fit(y2, x)[date] == pytest.approx(f[date])


def test_cross_fit_gap_and_outside_average():
    """With x = the date index and a learner that records its training dates, each block is trained
    without the `gap` dates around it, and outside dates get the mean of the fold predictions."""
    y = np.r_[np.full(5, np.nan), np.arange(20.0)]
    x = np.arange(25.0)[:, None]
    seen = []

    def recording_fit(x_train, y_train):
        seen.append(x_train[:, 0].copy())
        return lambda new: np.full(len(new), float(len(seen)))   # model j predicts j

    f = cross_fit(y, x, recording_fit, n_folds=4, gap=2)
    blocks = np.array_split(np.arange(5, 25), 4)
    for block, train in zip(blocks, seen):
        assert np.min(np.abs(train[:, None] - block[None, :])) > 2
    np.testing.assert_array_equal(f[5:10], 1.0)
    np.testing.assert_allclose(f[:5], (1 + 2 + 3 + 4) / 4)


def test_learners_recover_their_function():
    x = np.linspace(-2, 2, 200)[:, None]
    assert np.allclose(linear_fit(x, 1 + 3 * x[:, 0])(x), 1 + 3 * x[:, 0])
    target = x[:, 0] ** 2
    fitted = polynomial_fit(degree=3, alpha=1e-6)(x, target)(x)
    assert np.corrcoef(fitted, target)[0, 1] > 0.999


# --- Input checks --------------------------------------------------------------------------------

@pytest.mark.parametrize('y', [
    [np.nan, 1.0, np.nan, 2.0, 3.0],    # preview not contiguous
    [1.0, 2.0, 3.0],                    # no outside date
    [np.nan, 1.0, np.nan],              # a single preview date
    [[1.0, np.nan], [2.0, 3.0]],        # not 1-D
])
def test_invalid_timelines_are_rejected(y):
    with pytest.raises(ValueError):
        ppi_ci(y, np.zeros(np.size(y)))


def test_invalid_predictions_summaries_and_settings_are_rejected():
    y, x = one(n=20, m=10)
    with pytest.raises(ValueError):
        ppi_ci(y, np.zeros(len(y) - 1))
    with pytest.raises(ValueError):
        ppi_ci(y, np.r_[np.nan, np.zeros(len(y) - 1)])
    with pytest.raises(ValueError):
        lynch_wachter_ci(y, x[:-1])
    with pytest.raises(ValueError):
        ppi_ci(y, np.zeros(len(y)), k=len(y))
    with pytest.raises(ValueError):
        cross_fit(y, x, n_folds=1)
    with pytest.raises(ValueError):
        cross_fit(y, x, n_folds=10, gap=10)
