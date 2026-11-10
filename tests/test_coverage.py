"""Coverage study: output format, and the coverage results that theory predicts."""
import numpy as np
import pytest
from coverage import DESIGNS, coverage, methods, run_study
from simulate_y import YParams


def test_methods_and_output_columns():
    table = coverage(YParams(), n=50, n_rep=20)
    assert list(table.method) == ['naive', 'hac_k1', 'hac_k2', 'hac_k4', 'hac_k8', 'hac_rule', 'oracle']
    assert list(table.columns) == ['method', 'k', 'coverage', 'mc_se', 'mean_width']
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
    assert len(out) == 2 * 2 * 7
    assert set(out.design) == {'iid', 'ar'} and set(out.n) == {20, 40}
