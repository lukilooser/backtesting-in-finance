"""Influential dates (Part 5, statement 3.3.3): block deletion, block jackknife, trimmed mean, extremes."""
import numpy as np
import pytest
from inference import Interval, naive_ci, self_normalised_ci
from sensitivity import (
    block_deletion,
    block_jackknife_se,
    blocks,
    decision,
    extreme_dates,
    plot,
    summary,
    trimmed_mean,
)

Y = np.arange(1.0, 7.0)  # 1, ..., 6


def test_blocks():
    assert blocks(25, 12) == [(0, 12), (12, 24), (24, 25)]
    assert blocks(6, 2) == [(0, 2), (2, 4), (4, 6)]
    with pytest.raises(ValueError):
        blocks(6, 6)


def test_decision():
    assert decision(Interval(1, 0, 0.1, 2)) == 'positive'
    assert decision(Interval(-1, 0, -2, -0.1)) == 'negative'
    assert decision(Interval(0, 0, -1, 1)) == 'undecided'


def test_block_deletion_by_hand():
    # Deleting (1, 2), (3, 4), (5, 6) leaves means 4.5, 3.5, 2.5 around the full mean 3.5.
    table = block_deletion(Y, block=2)
    assert list(table.estimate) == pytest.approx([4.5, 3.5, 2.5])
    assert list(table.change) == pytest.approx([1.0, 0.0, -1.0])
    assert list(table['first']) == [0, 2, 4] and list(table['last']) == [1, 3, 5]
    assert list(table.n_dropped) == [2, 2, 2]


def test_block_jackknife_by_hand():
    # Deleted means 4.5, 3.5, 2.5: se^2 = (3 - 1) / 3 * (1 + 0 + 1) = 4/3.
    assert block_jackknife_se(Y, block=2) == pytest.approx(np.sqrt(4 / 3))
    with pytest.raises(ValueError):
        block_jackknife_se(Y, block=4)


def ar1(phi, n, seed):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n)
    y = np.empty(n)
    y[0] = e[0] / np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + e[t]
    return y


def test_block_jackknife_sees_the_dependence():
    # i.i.d.: close to the naive se. AR(1) with phi = 0.5: close to sqrt(Omega / n) = sqrt(4 / n), where
    # the naive se would only see sqrt(gamma_0 / n) = sqrt(1.33 / n). Averages over 100 series.
    iid = np.mean([block_jackknife_se(ar1(0.0, 1200, s), 24) / naive_ci(ar1(0.0, 1200, s)).se for s in range(100)])
    dep = np.mean([block_jackknife_se(ar1(0.5, 1200, s), 24) for s in range(100)])
    assert iid == pytest.approx(1.0, abs=0.05)
    assert dep == pytest.approx(np.sqrt(4 / 1200), rel=0.1)


def test_trimmed_mean():
    y = np.r_[np.arange(1.0, 19.0), 1000.0, -1000.0]   # n = 20: 5% trims one value on each side
    assert trimmed_mean(y, 0.05) == pytest.approx(np.arange(1.0, 19.0).mean())
    with pytest.raises(ValueError):
        trimmed_mean(Y, 0.5)


def test_extreme_dates():
    y = np.array([0.0, 0.0, 10.0, 0.0, -4.0])
    table = extreme_dates(y, dates=np.array([201, 202, 203, 204, 205]), top=2)
    assert list(table.date) == [203, 205]
    # Removing date 203 changes the mean from 1.2 to -1.0: by -(10 - 1.2) / 4 = -2.2.
    assert table['shift'].iloc[0] == pytest.approx((10 - 1.2) / 4)
    assert np.mean(np.delete(y, 2)) == pytest.approx(y.mean() - table['shift'].iloc[0])


def test_a_planted_episode_is_flagged():
    # Noise with mean 0, plus one year at +1. The naive interval is fooled into a positive value; the
    # dependence-robust intervals see the year-long shift as dependence and stay undecided. Deleting
    # that year is by far the largest change, and brings the estimate back near 0.
    rng = np.random.default_rng(4)
    y = rng.normal(0, 0.3, 120)
    y[36:48] += 1.0
    assert decision(naive_ci(y)) == 'positive'
    for method in ('self_norm', 'hac_andrews'):
        table = block_deletion(y, block=12, method=method)
        assert table.change.abs().idxmax() == 3
        assert table.change[3] < -0.08 and table.drop(index=3).change.abs().max() < 0.03
        assert table.decision[3] == 'undecided'


def test_an_episode_that_hides_an_effect_is_flagged():
    # Small true effect (+0.05) and one abnormal year (+2): the year inflates the self-normaliser, so the
    # full interval is undecided; deleting that year, and only that year, reveals a positive value.
    rng = np.random.default_rng(4)
    y = rng.normal(0.05, 0.3, 120)
    y[36:48] += 2.0
    table = block_deletion(y, block=12, method='self_norm', level=0.95)
    assert decision(self_normalised_ci(y)) == 'undecided'
    assert list(table.index[table.flips]) == [3] and table.decision[3] == 'positive'


def test_summary_and_plot(tmp_path):
    y = ar1(0.3, 120, 5) * 0.01 + 0.002
    out = summary(y, block=12)
    assert out['n'] == 120 and out['self_norm_flips'] >= 0
    assert {'se_naive', 'se_hac_andrews', 'se_block_jackknife', 'trimmed_mean_5pct'} <= set(out)
    dates = 200001 + np.arange(120)
    plot(y, dates, block_deletion(y, 12, dates=dates), tmp_path / 'figure.pdf')
    assert (tmp_path / 'figure.pdf').stat().st_size > 0
