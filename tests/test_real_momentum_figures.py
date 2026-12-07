"""Figure of the momentum sign check (scripts/real_momentum_figures.py), on the committed results."""
import real_momentum_figures
from real_momentum_figures import load


def test_the_committed_results_have_every_column_and_the_figure_draws(monkeypatch):
    months = load()
    assert {'yyyymm', 'slope', 'gross_fixed', 'gross_model', 'b_corr_feature'} <= set(months)
    assert months.yyyymm.min() == 196801 and months.yyyymm.max() == 201912
    saved = []
    monkeypatch.setattr(real_momentum_figures, '_save', lambda fig, name: saved.append(name))
    real_momentum_figures.figure(months)
    assert saved == ['real_momentum']
