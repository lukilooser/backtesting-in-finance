"""The exploratory feature splits in scripts/real_figures.py: rows, figure inputs and table."""
import numpy as np
import pytest
import real_figures
from real_figures import SPLIT_LABELS, load, split_rows


@pytest.fixture(scope='module')
def data():
    return load()


def test_rows_put_the_final_run_first_then_the_four_splits(data):
    rows = split_rows(data)
    assert list(rows.split) == ['final', 'analyst', 'event', 'small_b', 'small_b_all']
    assert set(rows.split) == set(SPLIT_LABELS)
    final = rows.iloc[0]
    assert final.ewc_low == pytest.approx(data['intervals'].set_index('method').low['EWC'])
    assert np.isnan(final.p_value)


def test_splits_were_run_from_a_commit_without_uncommitted_scripts():
    import json
    meta = json.loads((real_figures.SPLITS / 'run.json').read_text())
    assert meta['uncommitted_scripts'] is False and len(meta['commit']) == 40


def test_splits_table_has_one_line_per_row(data, tmp_path, monkeypatch):
    monkeypatch.setattr(real_figures, 'TABLES', tmp_path)
    real_figures.table_splits(data)
    text = (tmp_path / 'real_splits.tex').read_text()
    assert text.count('\\\\') == 1 + 5
    assert 'small\\_b\\_all' in text
