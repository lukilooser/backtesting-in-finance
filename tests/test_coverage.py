"""Coverage study: output format, and the coverage results that theory predicts, at the Part 0 rule
(one-sided 90% lower bounds) unless stated otherwise."""
from statistics import NormalDist

import numpy as np
import pytest
from coverage import COLUMNS, DESIGNS, coverage, evaluate, methods, run_study, score
from inference import Interval, naive_ci
from simulate_y import YParams, simulate_y

Z90 = NormalDist().inv_cdf(0.90)


def test_methods_and_output_columns():
    table = coverage(YParams(), n=50, n_rep=20)
    assert list(table.method) == ['naive', 'hac_k1', 'hac_k2', 'hac_k4', 'hac_k8', 'hac_rule', 'hac_andrews',
                                  'ewc_df4', 'ewc_df8', 'ewc_rule', 'ewc_auto', 'self_norm', 'oracle']
    assert list(table.columns) == ['method', 'k', 'coverage', 'mc_se', 'margin', 'buy', 'false_buy', 'mde']
    assert table.set_index('method').k['hac_rule'] == 3
    assert ((table.coverage >= 0) & (table.coverage <= 1)).all()


def test_bandwidths_too_large_for_n_are_skipped():
    assert 'hac_k8' not in methods(YParams(), n=8)


def test_reproducible():
    assert coverage(YParams(), n=30, n_rep=50, seed=1).equals(coverage(YParams(), n=30, n_rep=50, seed=1))


def test_oracle_margin_is_exact():
    p = YParams(phi=0.5)
    oracle = coverage(p, n=100, n_rep=50).set_index('method').loc['oracle']
    assert oracle.margin == pytest.approx(Z90 * np.sqrt(p.long_run_variance / 100), rel=1e-6)


def test_naive_covers_90_percent_under_iid():
    # 2000 replications: Monte Carlo se 0.67 points, so 90 +/- 2 is a 3-se band.
    table = coverage(DESIGNS['iid'], n=100, n_rep=2000, seed=2).set_index('method')
    assert table.coverage['naive'] == pytest.approx(0.90, abs=0.02)
    assert table.mc_se['naive'] == pytest.approx(np.sqrt(0.90 * 0.10 / 2000), rel=0.1)


def test_dependence_breaks_naive_and_hac_repairs_part_of_it():
    # phi = 0.6: the naive se is sqrt((1 - phi) / (1 + phi)) = 0.5 of the true one, so its one-sided 90%
    # bound covers about P(Z < 0.5 x 1.28) = 74%. The oracle covers 90%, HAC lies in between.
    table = coverage(YParams(phi=0.6, vol_ratio=1.0, tail_df=None), n=200, n_rep=1000, seed=3).set_index('method')
    assert table.coverage['naive'] == pytest.approx(0.74, abs=0.05)
    assert table.coverage['oracle'] == pytest.approx(0.90, abs=0.03)
    assert table.coverage['naive'] < table.coverage['hac_k1'] < table.coverage['hac_k8'] < table.coverage['oracle']


def test_run_study_reads_the_stock_and_cuts_every_length_from_the_same_series(tiny_stock):
    tiny_stock(['L1 iid', 'L1 ar'], reps=10, n_max=40)
    out = run_study({'iid': DESIGNS['iid'], 'ar': DESIGNS['ar']}, sample_sizes=(20, 40))
    assert len(out) == 2 * 2 * 13   # naive, 4 HAC k, HAC rule, Andrews, 4 EWC, self-norm, oracle
    assert set(out.design) == {'iid', 'ar'} and set(out.n) == {20, 40} and list(out.columns) == COLUMNS


def test_andrews_reports_its_average_bandwidth_and_beats_the_rule_under_strong_dependence():
    # phi = 0.6, n = 180: the rule keeps k = 4 while Andrews picks about 9 lags, closer to what
    # the dependence needs, so it covers more (common random numbers: same series for both).
    table = coverage(YParams(phi=0.6, vol_ratio=1.0, tail_df=None), n=180, n_rep=1000, seed=5,
                     lags=()).set_index('method')
    assert table.k['hac_andrews'] == pytest.approx(9, abs=0.8)
    assert table.coverage['hac_andrews'] > table.coverage['hac_rule'] + 0.01


def test_self_normalisation_is_calibrated_under_strong_dependence_at_a_price_in_margin():
    # phi = 0.6, n = 200: the HAC rule under-covers; the self-normalised bound does not estimate Omega,
    # so it stays close to 90%, with a larger margin than the oracle's.
    table = coverage(YParams(phi=0.6, vol_ratio=1.0, tail_df=None), n=200, n_rep=2000, seed=6,
                     lags=()).set_index('method')
    assert table.coverage['self_norm'] == pytest.approx(0.90, abs=0.025)
    assert table.coverage['self_norm'] > table.coverage['hac_rule'] + 0.02
    assert table.margin['self_norm'] > table.margin['oracle']


def test_score_by_hand():
    """Four series whose bounds are fixed by hand, theta = 0.5."""
    bounds = {0: (0.2, 0.8), 1: (-0.5, -0.1), 2: (-0.3, 0.4), 3: (0.6, 0.9)}

    def by_hand(series, level, sided):
        low, high = bounds[int(series[0])]
        return Interval((low + high) / 2, 0.0, low, high if sided == 'two' else np.inf)

    y = np.arange(4.0)[:, None]
    row = score(y, 0.5, {'fixed': (None, by_hand)}).iloc[0]
    assert row.coverage == 0.75                      # one-sided: every low but 0.6 is at most 0.5
    assert row.mc_se == pytest.approx(np.sqrt(0.75 * 0.25 / 4))
    assert row.margin == pytest.approx((0.3 + 0.2 + 0.35 + 0.15) / 4)
    assert (row.buy, row.false_buy) == (0.5, 0.0)    # theta > 0: the two buys are correct
    assert row.mde == pytest.approx(np.quantile([0.3, 1.0, 0.8, -0.1], 0.8))
    two = score(y, 0.5, {'fixed': (None, by_hand)}, sided='two').iloc[0]
    assert two.coverage == 0.25                      # only (0.2, 0.8) contains 0.5
    negative = score(y, -0.2, {'fixed': (None, by_hand)}).iloc[0]
    assert negative.false_buy == 0.5                 # now the two buys are false


def test_mde_is_the_improvement_bought_80_percent_of_the_time():
    """Shifting the series to a true mean of mde (same noise) makes the bound buy in 80% of them."""
    p = YParams(theta=0.0, phi=0.3)
    y = simulate_y(p, 120, 2000, seed=7)
    row = score(y, 0.0, {'naive': (None, naive_ci)}).iloc[0]
    shifted = score(y + row.mde, row.mde, {'naive': (None, naive_ci)}).iloc[0]
    assert shifted.buy == pytest.approx(0.80, abs=1e-3)


def test_evaluate_is_the_same_on_one_or_several_processes(monkeypatch):
    from functools import partial

    import coverage as module
    from inference import bootstrap_ci
    y = simulate_y(YParams(), 60, 60, seed=8)
    method = partial(bootstrap_ci, block_length=3, k=2)
    serial = evaluate(method, y)
    monkeypatch.setattr(module, 'WORKERS', 2)
    monkeypatch.setattr(module, 'SLOW', 0.0)
    assert np.array_equal(evaluate(method, y), serial)


@pytest.mark.parametrize('phi', [0.3, 0.6])
def test_naive_coverage_matches_theory_under_ar1(phi):
    """Positive control: the naive se is sqrt((1 - phi) / (1 + phi)) times the true one, so its one-sided
    90% bound covers Phi(1.28 sqrt((1 - phi) / (1 + phi))) (82.7% at 0.3, 73.9% at 0.6); the two-sided
    95% interval covers 2 Phi(1.96 sqrt(...)) - 1 (85.0% and 67.3%)."""
    z = NormalDist()
    ratio = np.sqrt((1 - phi) / (1 + phi))
    p = YParams(phi=phi, vol_ratio=1.0, tail_df=None)
    table = coverage(p, n=400, n_rep=2000, seed=4, lags=()).set_index('method')
    assert table.coverage['naive'] == pytest.approx(z.cdf(Z90 * ratio), abs=0.03)
    two = score(simulate_y(p, 400, 2000, 4), p.theta, {'naive': (None, naive_ci)}, level=0.95, sided='two')
    assert two.coverage.item() == pytest.approx(2 * z.cdf(z.inv_cdf(0.975) * ratio) - 1, abs=0.03)
