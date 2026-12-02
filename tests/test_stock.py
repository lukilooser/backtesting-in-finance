"""The stock of simulated Y_t (scripts/stock.py): stored once, loaded and cut to any preview length."""
import numpy as np
import pytest
import stock
from stock import Stock, build, load, path_of, scenarios


def test_every_study_scenario_is_registered_with_its_level():
    every = scenarios()
    assert {'L1 iid', 'L1 strong_ar', 'L1 phi=0.33', 'L1.5 strong_persistent', 'L2 signal_1', 'L2 null'} <= set(every)
    assert {s.level for s in every.values()} == {'Level 1', 'Level 1.5', 'Level 2'}
    # The window sweep keeps the preview fixed at 2000-2019: 240 months minus the window are measured.
    assert every['L2 window weak 120'].n_max == 120 and every['L2 window weak 120'].changes == {'window': 120}


def test_build_stores_and_load_reads_back(tiny_stock):
    tiny_stock(['L1 full'], reps=4, n_max=50)
    s = load('L1 full')
    assert s.ys.shape == (4, 50) and s.theta == scenarios()['L1 full'].params.theta
    assert s.omega == pytest.approx(scenarios()['L1 full'].params.long_run_variance)
    assert s.ratio_at(30) == pytest.approx(1.3 / 0.7)


def test_first_months_are_the_same_series_cut(tiny_stock):
    """A preview of n measured months is the first n months of the stored series, so every length uses
    the same simulated months."""
    tiny_stock(['L1 iid'], reps=3, n_max=40)
    s = load('L1 iid')
    assert np.array_equal(s.first(12), s.ys[:, :12])
    with pytest.raises(ValueError):
        s.first(41)


def test_level_2_omega_is_measured_across_the_series():
    ys = np.random.default_rng(0).normal(size=(400, 60))
    s = Stock('x', ys, theta=0.0, theta_se=0.01)
    assert s.omega_at(60) == pytest.approx(60 * ys.mean(axis=1).var(ddof=1))
    assert s.ratio_at(60) == pytest.approx(1.0, abs=0.2)


def test_build_skips_stored_scenarios(tiny_stock, monkeypatch):
    tiny_stock(['L1 iid'], reps=3, n_max=20)
    monkeypatch.setattr(stock, 'simulate', lambda *a, **k: pytest.fail('simulated again'))
    build(['L1 iid'])
    assert path_of('L1 iid').exists()


def test_missing_scenario_says_how_to_build_it(monkeypatch, tmp_path):
    monkeypatch.setattr(stock, 'STOCK', tmp_path)
    with pytest.raises(SystemExit, match='stock.py build'):
        load('L1 iid')
