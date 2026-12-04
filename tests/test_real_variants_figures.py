"""Figure and table of the exploratory pipeline variants (scripts/real_variants_figures.py)."""
import json

import numpy as np
import pytest
import real_variants_figures
from real_variants_figures import LABELS, VARIANTS, rows


@pytest.fixture(scope='module')
def table():
    return rows()


def test_rows_put_the_final_run_first_then_the_six_variants(table):
    assert list(table.variant) == ['final', 'half_scale', 'raw_target', 'top_bottom_20', 'exp_utility',
                                   'wide_alphas', 'combined']
    assert set(table.variant) == set(LABELS) and np.isnan(table.p_value.iloc[0])
    assert table.p_value.iloc[1:].between(0, 1).all()


def test_variants_were_run_from_a_commit_without_uncommitted_scripts():
    meta = json.loads((VARIANTS / 'run.json').read_text())
    assert meta['uncommitted_scripts'] is False and len(meta['commit']) == 40 and meta['eta'] == 5.0


def test_table_has_one_line_per_row(table, tmp_path, monkeypatch):
    import real_figures
    monkeypatch.setattr(real_figures, 'TABLES', tmp_path)
    real_variants_figures.table_tex(table)
    text = (tmp_path / 'real_variants.tex').read_text()
    assert text.count('\\\\') == 1 + len(table) and 'top\\_bottom\\_20' in text
