"""Self-normalised PPI / PPI++ (outside_data.ppi_ci and ppi_plus_ci with self_normalised=True)."""
import numpy as np
import pytest
from inference import hac_ci, newey_west_lag, self_normalised_ci
from outside_data import (
    _aligned_bridge_integral,
    cross_fit,
    ppi_ci,
    ppi_lambda,
    ppi_plus_ci,
)
from simulate_xy import XYParams, simulate_xy


def timeline(n=60, before=90, after=0, seed=0):
    """y on a contiguous preview (NaN elsewhere) and an unrelated f on every date."""
    rng = np.random.default_rng(seed)
    y = np.full(before + n + after, np.nan)
    y[before:before + n] = rng.normal(0.01, 0.02, n)
    return y, rng.normal(0.0, 0.01, len(y))


@pytest.mark.parametrize('after', [0, 30])
def test_lambda_zero_is_the_preview_only_self_normalised_interval(after):
    """With lam = 0 the outside dates carry no weight: exactly inference.self_normalised_ci."""
    y, f = timeline(after=after)
    ours = ppi_ci(y, f, lam=0.0, self_normalised=True)
    reference = self_normalised_ci(y[np.isfinite(y)])
    np.testing.assert_allclose(ours, reference, rtol=1e-12)


def test_integral_matches_a_fine_grid():
    """The exact step-function integral equals the midpoint rule on a grid that refines every step."""
    rng = np.random.default_rng(1)
    preview = np.zeros(12, dtype=bool)
    preview[4:9] = True                                   # n = 5 preview dates, m = 7 outside dates
    psi = rng.normal(size=12)
    psi[preview] -= psi[preview].mean()                  # centred in each group, as the influence series
    psi[~preview] -= psi[~preview].mean()
    grid = 5 * 7 * 6
    r = (np.arange(grid) + 0.5) / grid
    cum_in = np.concatenate([[0.0], np.cumsum(psi[preview])])
    cum_out = np.concatenate([[0.0], np.cumsum(psi[~preview])])
    partial = cum_in[np.floor(r * 5).astype(int)] + cum_out[np.floor(r * 7).astype(int)]
    assert _aligned_bridge_integral(psi, preview) == pytest.approx(np.mean(partial ** 2), rel=1e-12)


def test_outside_dates_count_on_their_own_clock():
    """Moving the outside dates' deviations around within their group changes the self-normaliser,
    moving the preview to another position on the timeline does not."""
    y, f = timeline(after=0, seed=2)
    end = ppi_ci(y, f, lam=1.0, self_normalised=True)
    moved = np.concatenate([y[90:], y[:90]]), np.concatenate([f[90:], f[:90]])   # preview first
    start = ppi_ci(*moved, lam=1.0, self_normalised=True)
    assert start.estimate == pytest.approx(end.estimate) and start.se == pytest.approx(end.se, rel=1e-12)
    shuffled = f.copy()
    shuffled[:90] = shuffled[:90][::-1]
    assert ppi_ci(y, shuffled, lam=1.0, self_normalised=True).se != pytest.approx(end.se, rel=1e-6)


def test_ppi_plus_keeps_the_tuned_estimate_and_is_symmetric():
    params = XYParams(r2=0.6)
    ys, xs = simulate_xy(params, n=100, m=300, n_series=1, seed=3)
    y = ys[0]
    f = cross_fit(y, xs[0])
    sn = ppi_plus_ci(y, f, self_normalised=True)
    hac = ppi_plus_ci(y, f)
    assert sn.estimate == pytest.approx(hac.estimate)
    assert sn.estimate - sn.low == pytest.approx(sn.high - sn.estimate)
    lam = ppi_lambda(y, f)
    assert sn.estimate == pytest.approx(ppi_ci(y, f, lam=lam, self_normalised=True).estimate)


def test_scale_and_shift_equivariance():
    """Y_t -> c Y_t + b and f_t -> c f_t + b: the interval moves with b and scales with c (lam unchanged)."""
    params = XYParams(r2=0.3)
    ys, xs = simulate_xy(params, n=80, m=200, n_series=1, seed=4)
    y, f = ys[0], cross_fit(ys[0], xs[0])
    base = ppi_plus_ci(y, f, self_normalised=True)
    moved = ppi_plus_ci(3 * y + 0.5, 3 * f + 0.5, self_normalised=True)
    assert moved.estimate == pytest.approx(3 * base.estimate + 0.5)
    assert moved.width == pytest.approx(3 * base.width)


def test_unsupported_level_is_rejected():
    y, f = timeline()
    with pytest.raises(ValueError):
        ppi_ci(y, f, self_normalised=True, level=0.85)   # 0.80 is tabulated since the one-sided bounds


def test_coverage_with_a_persistent_market_state():
    """Positive control: with persistent summaries (x_ar = 0.9) and n = 100, HAC (k = 4) covers about
    64% and the self-normalised PPI++ interval about 89% (2000 timelines); 300 here."""
    params = XYParams(r2=0.6, x_ar=0.9)
    n = 100
    ys, xs = simulate_xy(params, n=n, m=400, n_series=300, seed=5)
    k = newey_west_lag(n)
    hits = {'hac': [], 'sn': []}
    for y, x in zip(ys, xs):
        f = cross_fit(y, x)
        for name, iv in (('hac', hac_ci(y[np.isfinite(y)], k=k)), ('sn', ppi_plus_ci(y, f, k=k, self_normalised=True))):
            hits[name].append(iv.low <= params.theta <= iv.high)
    assert np.mean(hits['sn']) > np.mean(hits['hac']) + 0.1
    assert 0.83 <= np.mean(hits['sn']) <= 0.995
