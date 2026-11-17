"""Coverage study: output format, and the coverage results that theory predicts."""
from statistics import NormalDist

import numpy as np
import pytest
from coverage import DESIGNS, coverage, methods, run_study, score
from inference import Interval
from simulate_y import YParams


def test_methods_and_output_columns():
    table = coverage(YParams(), n=50, n_rep=20)
    assert list(table.method) == ['naive', 'hac_k1', 'hac_k2', 'hac_k4', 'hac_k8', 'hac_rule', 'hac_andrews',
                                  'ewc_df4', 'ewc_df8', 'ewc_rule', 'ewc_auto', 'self_norm', 'oracle']
    assert list(table.columns) == ['method', 'k', 'coverage', 'mc_se', 'mean_width', 'buy', 'dont_buy', 'wrong_call']
    assert table.set_index('method').k['hac_rule'] == 3
    assert ((table.coverage >= 0) & (table.coverage <= 1)).all()


def test_bandwidths_too_large_for_n_are_skipped():
    assert 'hac_k8' not in methods(YParams(), n=8)


def test_reproducible():
    assert coverage(YParams(), n=30, n_rep=50, seed=1).equals(coverage(YParams(), n=30, n_rep=50, seed=1))


def test_oracle_width_is_exact():
    p = YParams(phi=0.5)
    oracle = coverage(p, n=100, n_rep=50).set_index('method').loc['oracle']
    assert oracle.mean_width == pytest.approx(2 * 1.959964 * np.sqrt(p.long_run_variance / 100), rel=1e-6)


def test_naive_covers_95_percent_under_iid():
    # 2000 replications: Monte Carlo se 0.5 points, so 95 +/- 1.5 is a 3-se band.
    table = coverage(DESIGNS['iid'], n=100, n_rep=2000, seed=2).set_index('method')
    assert table.coverage['naive'] == pytest.approx(0.95, abs=0.015)
    assert table.mc_se['naive'] == pytest.approx(np.sqrt(0.95 * 0.05 / 2000), rel=0.1)


def test_dependence_breaks_naive_and_hac_repairs_part_of_it():
    # phi = 0.6: the naive se is sqrt((1 - phi) / (1 + phi)) = 0.5 of the true one, so its 95%
    # interval covers about P(|Z| < 0.98) = 67%. The oracle covers 95%, HAC lies in between.
    table = coverage(YParams(phi=0.6, vol_ratio=1.0, tail_df=None), n=200, n_rep=1000, seed=3).set_index('method')
    assert table.coverage['naive'] == pytest.approx(0.67, abs=0.05)
    assert table.coverage['oracle'] == pytest.approx(0.95, abs=0.02)
    assert table.coverage['naive'] < table.coverage['hac_k1'] < table.coverage['hac_k8'] < table.coverage['oracle']


def test_run_study_stacks_designs_and_sizes():
    out = run_study({'iid': DESIGNS['iid'], 'ar': DESIGNS['ar']}, sample_sizes=(20, 40), n_rep=10)
    assert len(out) == 2 * 2 * 13   # naive, 4 HAC k, HAC rule, Andrews, 4 EWC, self-norm, oracle
    assert set(out.design) == {'iid', 'ar'} and set(out.n) == {20, 40}


def test_andrews_reports_its_average_bandwidth_and_beats_the_rule_under_strong_dependence():
    # phi = 0.6, n = 180: the rule keeps k = 4 while Andrews picks about 9 lags, closer to what
    # the dependence needs, so it covers more (common random numbers: same series for both).
    table = coverage(YParams(phi=0.6, vol_ratio=1.0, tail_df=None), n=180, n_rep=1000, seed=5,
                     lags=()).set_index('method')
    assert table.k['hac_andrews'] == pytest.approx(9, abs=0.8)
    assert table.coverage['hac_andrews'] > table.coverage['hac_rule'] + 0.01


def test_self_normalisation_is_calibrated_under_strong_dependence_at_a_price_in_width():
    # phi = 0.6, n = 200: HAC under-covers (about 87%); the self-normalised interval does not
    # estimate Omega, so it stays close to 95% (about 92% at n = 50), with intervals wider than the oracle's.
    table = coverage(YParams(phi=0.6, vol_ratio=1.0, tail_df=None), n=200, n_rep=2000, seed=6,
                     lags=()).set_index('method')
    assert table.coverage['self_norm'] == pytest.approx(0.95, abs=0.02)
    assert table.coverage['self_norm'] > table.coverage['hac_rule'] + 0.05
    assert table.mean_width['self_norm'] > table.mean_width['oracle']


def test_score_by_hand():
    """Four series whose intervals are fixed by hand: one per decision, theta = 0.5."""
    bounds = {0: (0.2, 0.8), 1: (-0.5, -0.1), 2: (-0.3, 0.4), 3: (0.6, 0.9)}   # buy, don't buy, undecided, buy

    def by_hand(series, level):
        low, high = bounds[int(series[0])]
        return Interval((low + high) / 2, 0.0, low, high)

    row = score(np.arange(4.0)[:, None], 0.5, {'fixed': (None, by_hand)}).iloc[0]
    assert row.coverage == 0.25                      # only (0.2, 0.8) contains 0.5
    assert row.mc_se == pytest.approx(np.sqrt(0.25 * 0.75 / 4))
    assert row.mean_width == pytest.approx((0.6 + 0.4 + 0.7 + 0.3) / 4)
    assert (row.buy, row.dont_buy, row.wrong_call) == (0.5, 0.25, 0.25)  # don't buy is wrong as theta > 0
    negative = score(np.arange(4.0)[:, None], -0.2, {'fixed': (None, by_hand)}).iloc[0]
    assert negative.wrong_call == 0.5                # now the two buys are wrong


@pytest.mark.parametrize('phi', [0.3, 0.6])
def test_naive_coverage_matches_theory_under_ar1(phi):
    """Positive control: the naive se is sqrt((1 - phi) / (1 + phi)) times the true one, so its 95%
    interval covers 2 Phi(1.96 sqrt((1 - phi) / (1 + phi))) - 1 (85.0% at 0.3, 67.3% at 0.6)."""
    z = NormalDist()
    theory = 2 * z.cdf(z.inv_cdf(0.975) * np.sqrt((1 - phi) / (1 + phi))) - 1
    p = YParams(phi=phi, vol_ratio=1.0, tail_df=None)
    table = coverage(p, n=400, n_rep=2000, seed=4, lags=()).set_index('method')
    assert table.coverage['naive'] == pytest.approx(theory, abs=0.03)
