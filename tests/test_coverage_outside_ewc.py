"""Level 1 study of PPI++ with the EWC variance (scripts/coverage_outside_ewc.py), on tiny runs."""
import numpy as np
from coverage_outside import coverage_outside
from coverage_outside_ewc import METHODS, coverage_outside_ewc, methods
from simulate_xy import XYParams


def test_methods_and_columns():
    table = coverage_outside_ewc(XYParams(r2=0.6), n=50, m=100, n_rep=10)
    assert list(table.method) == METHODS == list(methods(50))
    assert table.mean_lambda[table.method.str.startswith('ppi++')].between(0, 1).all()
    assert table.mean_lambda[~table.method.str.startswith('ppi++')].isna().all()


def test_same_series_as_coverage_outside():
    """Common random numbers: the shared methods give the same numbers as the main Part 4 study."""
    ours = coverage_outside_ewc(XYParams(r2=0.3), n=50, m=100, n_rep=10, seed=4).set_index('method')
    main = coverage_outside(XYParams(r2=0.3), n=50, m=100, n_rep=10, seed=4).set_index('method')
    for name in ('hac', 'sn', 'ppi++_sn'):
        assert np.isclose(ours.mean_width[name], main.mean_width[name])
