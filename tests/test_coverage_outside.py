"""Outside-data study on simulated series: output format, equal preview budget, and the results theory predicts."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from coverage_outside import (
    DESIGNS,
    METHODS,
    coverage_outside,
    methods,
    plot,
    run_study,
    simulate_series,
)
from simulate_xy import XYParams
from simulate_y import YParams

IID = YParams(phi=0.0, vol_ratio=1.0, tail_df=None)


def test_methods_and_output_columns():
    table = coverage_outside(XYParams(), n=50, m=100, n_rep=10)
    assert list(table.method) == METHODS == list(methods(50))
    assert list(table.columns) == ['method', 'k', 'coverage', 'mc_se', 'margin', 'buy', 'false_buy', 'mde',
                                   'mean_lambda']
    bandwidths = table.set_index('method').k
    assert (bandwidths.drop('sn') == 3).all() and np.isnan(bandwidths['sn'])  # HAC rule for n = 50; SN has none
    lambdas = table.set_index('method').mean_lambda
    tuned = ['ppi++', 'ppi++_poly', 'ppi++_sn']
    assert lambdas[tuned].notna().all() and lambdas.drop(tuned).isna().all()


def test_reproducible():
    a = coverage_outside(XYParams(), n=30, m=40, n_rep=20, seed=1)
    assert a.equals(coverage_outside(XYParams(), n=30, m=40, n_rep=20, seed=1))


def test_predictions_use_the_preview_only():
    """Equal preview budget: the predictors are fitted on preview dates only, so changing Y_t outside
    the preview (where it is not observed) cannot matter, and both predictions cover every date."""
    y, _, f_linear, f_poly, f_sn = simulate_series(XYParams(), n=40, m=30, n_rep=1, seed=2)[0]
    assert np.isnan(y[:30]).all() and np.isfinite(y[30:]).all()
    assert all(np.isfinite(f).all() and len(f) == len(y) for f in (f_linear, f_poly, f_sn))


def test_run_study_stacks_the_grid():
    out = run_study({'no_signal': DESIGNS['no_signal']}, persistence=(0.0, 0.9), outside=(20,),
                    sample_sizes=(30,), n_rep=5)
    assert len(out) == 2 * len(METHODS)
    assert set(out.x_ar) == {0.0, 0.9} and set(out.m) == {20} and set(out.n) == {30}


def test_figure_is_written(tmp_path):
    out = run_study({'no_signal': DESIGNS['no_signal']}, persistence=(0.0,), outside=(20, 40),
                    sample_sizes=(30,), n_rep=5)
    plot(out, tmp_path / 'outside.pdf', n=30)
    assert (tmp_path / 'outside.pdf').stat().st_size > 0


def test_design_names_survive_a_csv_round_trip(tmp_path):
    """pandas reads strings such as 'null' or 'NA' back as missing values: design names must not be one."""
    out = run_study({name: DESIGNS[name] for name in DESIGNS}, persistence=(0.0,), outside=(20,),
                    sample_sizes=(30,), n_rep=2)
    out.to_csv(tmp_path / 'r.csv', index=False)
    assert set(pd.read_csv(tmp_path / 'r.csv').design) == set(DESIGNS)


def test_outside_data_narrows_when_x_predicts_linearly():
    """i.i.d. design with R^2 = 0.6, m = 1000: theory margin ratio sqrt(0.4 + 0.6 * 180 / 1180) = 0.70."""
    p = XYParams(r2=0.6, x_ar=0.0, noise=IID)
    table = coverage_outside(p, n=180, m=1000, n_rep=300, seed=3).set_index('method')
    hac = table.margin['hac']
    assert table.margin['lw'] / hac == pytest.approx(0.70, abs=0.04)
    assert table.margin['ppi++'] / hac == pytest.approx(0.70, abs=0.05)
    assert table.mean_lambda['ppi++'] == pytest.approx(1000 / 1180, abs=0.1)
    for method in ('hac', 'lw', 'ppi++'):
        assert table.coverage[method] == pytest.approx(0.90, abs=0.05)   # one-sided 90% bounds


def test_tuned_lambda_shrinks_towards_zero_without_signal():
    table = coverage_outside(replace(DESIGNS['no_signal'], x_ar=0.0), n=180, m=400, n_rep=200, seed=4)
    assert abs(table.set_index('method').mean_lambda['ppi++']) < 0.1
