"""Figures and table of the top/bottom 10% book (scripts/real_book10_figures.py), on made-up results."""
import numpy as np
import pandas as pd
import real_book10_figures
from real_book10_figures import BOOKS, PERIODS, load


def _fake_results(folder):
    rng = np.random.default_rng(0)
    index = pd.Index([y * 100 + m for y in range(1968, 2020) for m in range(1, 13)], name='yyyymm')
    columns = pd.MultiIndex.from_product([list(BOOKS), ['q0', 'q1', 'y', 'turnover0', 'turnover1']])
    pd.DataFrame(rng.normal(0.001, 0.01, (len(index), len(columns))), index=index, columns=columns).to_csv(
        folder / 'long_history.csv')
    rows = [{'book': b, 'period': p, 'months': 180, 'mean_y': 1e-4, 'ewc_low': -5e-4, 'ewc_low_bonferroni': -9e-4,
             'p_value': 0.4, 'q0': 0.0, 'q1': 0.0, 'sharpe0': 0.1, 'sharpe1': 0.2, 'turnover0': 1.4, 'turnover1': 1.5}
            for p in PERIODS for b in BOOKS]
    pd.DataFrame(rows).to_csv(folder / 'by_period.csv', index=False)
    pd.DataFrame([{'variant': 'top_bottom_10', 'mean_y': 1e-4}]).to_csv(folder / 'variants.csv', index=False)


def test_draws_both_figures_and_one_table_line_per_book_and_period(tmp_path, monkeypatch):
    import real_figures
    _fake_results(tmp_path)
    data = load(tmp_path)
    assert data['history'].columns.nlevels == 2 and set(data['history'].columns.get_level_values(0)) == set(BOOKS)
    saved = []
    monkeypatch.setattr(real_book10_figures, '_save', lambda fig, name: saved.append(name))
    monkeypatch.setattr(real_figures, 'TABLES', tmp_path)
    real_book10_figures.figure(data)
    real_book10_figures.figure_books(data)
    real_book10_figures.table(data)
    assert saved == ['real_book10', 'real_book10_books']
    assert (tmp_path / 'real_book10.tex').read_text().count('\\\\') == 1 + len(PERIODS) * len(BOOKS)
