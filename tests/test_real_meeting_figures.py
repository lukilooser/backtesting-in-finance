"""Summary figures of the checks after the final run (scripts/real_meeting_figures.py), on the committed results."""
import numpy as np
import pytest
import real_meeting_figures as rmf


@pytest.fixture(scope='module')
def data():
    return rmf.load()


def test_the_final_run_appears_with_its_registered_numbers(data):
    rows = rmf.vs_noise_rows(data).set_index(['book', 'period'])
    final = rows.loc[('price_b_z vs price_b', '2005-2019')]
    assert final['mean'] == pytest.approx(-2.2, abs=0.05) and final['low'] == pytest.approx(-7.6, abs=0.05)


def test_costs_add_up_and_the_noise_book_earns_nothing_before_costs(data):
    table = rmf.costs_rows(data)
    np.testing.assert_allclose(table.gross - table.cost, table.net)
    assert abs(table.set_index('book').gross['noise feature']) < 5e-4


def test_every_figure_draws(data, monkeypatch):
    saved = []
    monkeypatch.setattr(rmf, '_save', lambda fig, name: saved.append(name))
    for draw in (rmf.signals_periods, rmf.vs_noise, rmf.costs, rmf.by_year, rmf.scale, rmf.momentum_gain):
        draw(data)
    assert saved == ['real_signals_periods', 'real_vs_noise', 'real_costs', 'real_by_year', 'real_scale',
                     'real_momentum_gain']


def test_gain_intervals_contain_the_mean_and_match_the_final_run(data):
    rows = rmf.gain_rows(data)
    assert ((rows.low < rows['mean']) & (rows['mean'] < rows.high)).all()
    final = rows[(rows.gain == 'Z added to B (the final run)') & (rows.period == '2005-2019')].iloc[0]
    assert final.low == pytest.approx(-7.6, abs=0.05) and final.months == 180
