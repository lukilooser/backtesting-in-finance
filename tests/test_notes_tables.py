"""LaTeX tables of the simulation results (scripts/notes_tables.py): written from the saved results."""
import notes_tables
import pandas as pd
import pytest


@pytest.fixture
def folders(monkeypatch, tmp_path):
    monkeypatch.setattr(notes_tables, 'RESULTS', tmp_path)
    monkeypatch.setattr(notes_tables, 'OUT', tmp_path / 'tables')
    return tmp_path


def test_level1_table_has_one_row_per_design_and_n(folders):
    rows = [{'design': d, 'n': n, 'method': m, 'coverage': 0.9, 'margin': 1.0}
            for d in notes_tables.L1_LABELS for n in (60, 180) for m, _ in notes_tables.Y_ONLY]
    pd.DataFrame(rows).to_csv(folders / 'coverage_level1.csv', index=False)
    notes_tables.level1()
    text = (folders / 'tables' / 'level1_coverage.tex').read_text(encoding='utf-8')
    assert text.startswith('\\begin{tabular}') and text.rstrip().endswith('\\end{tabular}')
    assert text.count('90.0') == len(rows) and text.count('\\\\') == 1 + 2 * len(notes_tables.L1_LABELS)


def test_coverage_and_margin_relative_to_the_oracle(folders):
    rows = [{'design': 'iid', 'method': m, 'coverage': 0.85, 'margin': 2.0 if m == 'oracle' else 1.0}
            for m, _ in notes_tables.Y_ONLY]
    notes_tables._coverage_margin(pd.DataFrame(rows), {'iid': 'default'}, 'x')
    text = (folders / 'tables' / 'x.tex').read_text(encoding='utf-8')
    assert '85.0 (0.50)' in text and '85.0 (1.00)' in text


def test_missing_results_are_skipped(folders, capsys, monkeypatch):
    monkeypatch.setattr('sys.argv', ['notes_tables.py'])
    notes_tables.main()
    assert 'skipped' in capsys.readouterr().out


def test_only_writes_the_requested_tables(folders, capsys, monkeypatch):
    monkeypatch.setattr('sys.argv', ['notes_tables.py', '--only', 'level1'])
    notes_tables.main()
    out = capsys.readouterr().out
    assert 'level1: skipped' in out and 'power' not in out
