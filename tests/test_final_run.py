"""The final-run script (scripts/final_run.py), on small synthetic panels only: no real data is read."""
import json
import sys

import final_run
import numpy as np
import pandas as pd
import pytest
from config import Settings
from final_run import outside_start, up_to_preview_end
from synthetic import PanelParams, simulate_panel

SETTINGS = Settings(preview_start=199601, preview_end=200412, window=24, validation_months=6)


@pytest.fixture(scope='module')
def panel():
    """40 stocks from 1993 (36 months before the preview) to 2005 (12 months after it)."""
    return simulate_panel(PanelParams(n_stocks=40, start=199301, end=200512, corr_zb=0.3), seed=3)


@pytest.fixture(scope='module')
def result(panel, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp('final')
    meta = final_run.final_run(*panel, SETTINGS, out_dir, 'test')
    return out_dir, meta


def test_writes_every_output(result):
    out_dir, meta = result
    for name in ('y_series.csv', 'intervals.csv', 'conclusion.txt', 'states.csv', 'sensitivity.csv',
                 'sensitivity_summary.csv', 'extreme_dates.csv', 'sensitivity.pdf', 'outside.csv',
                 'outside_predictor.csv', 'dependence.csv', 'overlap.csv', 'preview_lengths.csv', 'run.json'):
        assert (out_dir / name).exists(), name
    assert json.loads((out_dir / 'run.json').read_text())['conclusion'] == meta['conclusion']


def test_y_lives_on_the_preview_evaluation_dates_only(result):
    out_dir, _ = result
    y = pd.read_csv(out_dir / 'y_series.csv')
    assert len(y) == SETTINGS.n_eval == 84
    assert y.yyyymm.iloc[0] == 199801 and y.yyyymm.iloc[-1] == SETTINGS.preview_end
    assert np.isfinite(y.y).all()


def test_main_interval_comes_first_and_matches_the_part0_choice(result):
    out_dir, meta = result
    intervals = pd.read_csv(out_dir / 'intervals.csv')
    assert intervals.method.iloc[0] == 'EWC' and intervals.role.iloc[0] == 'main'
    assert meta['settings']['ewc_terms'] == 8 and meta['settings']['confidence'] == 0.90
    assert meta['settings']['sided'] == 'lower'                      # Part 0 as amended on 30 November
    assert (intervals.high == float('inf')).all()                   # one-sided lower bounds


def test_outside_dates_and_point16_methods(result):
    out_dir, meta = result
    # f needs one training window: it starts in 199501; Y_t starts in 199801, so m = 36 outside dates.
    assert meta['outside_start'] == 199301
    assert meta['outside'] == {'n': 84, 'm': 36, 'first_outside_date': 199501}
    outside = pd.read_csv(out_dir / 'outside.csv')
    secondary = outside[outside.role == 'secondary']
    assert len(secondary) == 1 and secondary.method.iloc[0] == 'PPI++ (self-normalised), f = mlp imputation'
    assert (outside.role == 'robustness').sum() == 1
    assert outside.lam.between(0, 1).all()
    predictors = pd.read_csv(out_dir / 'outside_predictor.csv')
    assert len(predictors) == 120 and predictors.y.isna().sum() == 36
    assert np.isfinite(predictors[['f_mlp', 'f_linear']].to_numpy()).all()


def test_months_after_the_preview_are_dropped(panel):
    trimmed = up_to_preview_end(panel[0], SETTINGS)
    assert trimmed.yyyymm.max() == SETTINGS.preview_end
    assert len(trimmed) == (panel[0].yyyymm <= SETTINGS.preview_end).sum()


def test_outside_start_stops_at_a_month_without_additional_data_or_at_a_gap(panel):
    data, baseline, additional = panel
    assert outside_start(data, baseline, additional, SETTINGS) == 199301
    empty = data.copy()
    empty.loc[empty.yyyymm == 199406, additional] = np.nan
    assert outside_start(empty, baseline, additional, SETTINGS) == 199407
    gap = data[data.yyyymm != 199510]
    assert outside_start(gap, baseline, additional, SETTINGS) == 199511


def test_real_run_refuses_to_run_twice_or_from_uncommitted_scripts(tmp_path, monkeypatch):
    def no_real_data(*args, **kwargs):
        raise AssertionError('the real data must not be read in the tests')

    monkeypatch.setattr(final_run, 'load_data', no_real_data)
    monkeypatch.setattr(final_run, 'RESULTS', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['final_run.py', '--real'])
    (tmp_path / 'final').mkdir()
    with pytest.raises(SystemExit, match='already been done'):
        final_run.main()
    (tmp_path / 'final').rmdir()
    monkeypatch.setattr(final_run, 'git_state', lambda: ('abc', True))
    with pytest.raises(SystemExit, match='uncommitted'):
        final_run.main()


def test_a_mode_is_required(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['final_run.py'])
    with pytest.raises(SystemExit):
        final_run.main()


def test_part0_diagnostics_are_reported(result):
    """Points 19-20: the dependence of Y_t and the overlap of Z with B, with the readings fixed in Part 0."""
    out_dir, meta = result
    assert meta['dependence']['regime'] in ('weak', 'moderate', 'strong')
    assert meta['dependence']['ratio_ewc'] > 0
    overlap = pd.read_csv(out_dir / 'overlap.csv')
    assert list(overlap.columns) == ['feature', 'present', 'multiple_corr']
    assert len(overlap) == len(meta['additional'])
    # The dry-run panel links Z to B (corr_zb = 0.3, plus a non-linear part): a clear but partial overlap.
    assert 0.1 < meta['overlap']['median_multiple_corr'] < 0.8 and not meta['overlap']['redundant']


def test_shorter_previews_are_reported(result):
    """Point 21: the last 12, 24 and 60 measured months of the 84 of the dry run, with reliability flags."""
    out_dir, meta = result
    table = pd.read_csv(out_dir / 'preview_lengths.csv')
    assert list(table.measured_months) == [12, 24, 60]
    assert len(meta['preview_lengths']) == 3
    assert table.reliable.dtype == bool
