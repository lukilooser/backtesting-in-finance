"""Figures and tables of the final run (scripts/real_figures.py): they read the committed results only."""
import numpy as np
import pandas as pd
import pytest
import real_figures
from real_figures import BOUNDS, OUTSIDE, STYLE, halves_split, load, months
from states import halves


@pytest.fixture(scope='module')
def data():
    return load()


def test_reads_the_committed_results_not_the_licensed_folder():
    assert real_figures.FINAL.parts[-3:] == ('report', 'results', 'final')


def test_every_method_of_the_figure_is_in_the_results_and_has_a_style(data):
    assert set(BOUNDS) <= set(data['intervals'].method)
    assert set(OUTSIDE) <= set(data['outside'].method)
    assert set(BOUNDS.values()) | set(OUTSIDE.values()) <= set(STYLE)


def test_months_are_mid_month_decimal_years():
    assert months([200501, 200512]) == pytest.approx([2005 + 0.5 / 12, 2005 + 11.5 / 12])


def test_halves_split_matches_the_halves_of_the_states_analysis(data):
    dates = data['y_series'].yyyymm.to_numpy()
    later = halves(len(dates)) == 'later'
    split = halves_split(dates)
    assert (months(dates)[later] > split).all() and (months(dates)[~later] < split).all()


def test_tables_are_written_with_the_final_numbers(data, tmp_path, monkeypatch):
    monkeypatch.setattr(real_figures, 'TABLES', tmp_path)
    real_figures.table_bounds(data)
    real_figures.table_diagnostics(data)
    real_figures.table_previews(data)
    bounds = (tmp_path / 'real_bounds.tex').read_text()
    main = data['intervals'].set_index('method').loc['EWC']
    assert f'{1e4 * main.low:+.1f}'.replace('-', '$-$') in bounds
    assert bounds.count('\\\\') == 1 + len(data['intervals']) + len(data['outside'])
    previews = (tmp_path / 'real_previews.tex').read_text()
    assert previews.count('\\\\') == 1 + len(data['preview_lengths'])
    assert '180' in (tmp_path / 'real_diagnostics.tex').read_text()


def test_overlap_and_previews_are_complete(data):
    assert isinstance(data['overlap'], pd.DataFrame) and data['overlap'].multiple_corr.between(0, 1).all()
    assert np.isfinite(data['preview_lengths'][['ewc_low', 'self_norm_low', 'mde80']].to_numpy()).all()
