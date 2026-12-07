"""Figure and tables of the sanity checks (scripts/real_sanity_figures.py), on the committed results."""
import json

import numpy as np
import pytest
import real_sanity_figures
from real_sanity_figures import LADDER, PERIODS, SANITY, load


@pytest.fixture(scope='module')
def data():
    return load()


def test_checks_were_run_from_a_commit_without_uncommitted_scripts():
    meta = json.loads((SANITY / 'run.json').read_text())
    assert meta['uncommitted_scripts'] is False and len(meta['commit']) == 40
    assert meta['timing']['share_equal'] == 1.0


def test_every_book_of_the_figure_is_in_the_results(data):
    assert set(LADDER) <= set(data['books'].columns)
    assert set(PERIODS) <= set(data['ladder'].period)
    assert np.isfinite(data['books'][list(LADDER)].to_numpy()).all()


def test_the_final_run_model_appears_twice_with_the_same_books(data):
    np.testing.assert_allclose(data['books'].price_b_z, data['books'].price_b_z_again)


def test_tables_have_one_line_per_book_and_signal(data, tmp_path, monkeypatch):
    import real_figures
    monkeypatch.setattr(real_figures, 'TABLES', tmp_path)
    real_sanity_figures.table_ladder(data)
    real_sanity_figures.table_signals(data)
    assert (tmp_path / 'real_sanity_ladder.tex').read_text().count('\\\\') == 2 + len(LADDER) + 3
    assert (tmp_path / 'real_sanity_signals.tex').read_text().count('\\\\') == 2 + data['signals'].feature.nunique()
