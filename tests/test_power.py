"""Power of the decision rule (scripts/power.py): mde from the stored series, months needed, plug-in formula."""
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from power import mde_cell, mde_plugin, mde_table, months_needed, plugin_factor


def test_plugin_factor_is_the_sum_of_two_student_quantiles():
    assert plugin_factor(8) == pytest.approx(1.3968 + 0.8889, abs=1e-3)       # t_0.90 + t_0.80 with 8 df
    z = NormalDist().inv_cdf
    assert plugin_factor(10_000) == pytest.approx(z(0.90) + z(0.80), abs=1e-3)
    assert mde_plugin(4.0, 100, 8) == pytest.approx(plugin_factor(8) * 0.2)


def test_mde_table_on_a_small_stock(tiny_stock):
    tiny_stock(['L1 iid'], reps=400, n_max=60)
    table = mde_table(['L1 iid'], n_grid=(12, 60, 120), methods=('naive', 'oracle', 'ewc_df8'))
    assert set(table.n) == {12, 60}                                            # 120 > stored length
    oracle = table[(table.method == 'oracle')].set_index('n')
    # i.i.d. normal: the oracle bound is bought at d with 80% power from (z_0.90 + z_0.80) sigma / sqrt(n).
    z = NormalDist().inv_cdf
    assert oracle.mde_sd[60] == pytest.approx((z(0.90) + z(0.80)) / np.sqrt(60), rel=0.12)
    assert oracle.coverage[60] == pytest.approx(0.90, abs=0.05)
    ewc = table[table.method == 'ewc_df8'].set_index('n')
    assert ewc.mde_plugin[60] == pytest.approx(ewc.mde[60], rel=0.2)          # the real-data formula
    assert np.allclose(table.coverage + table.false_buy_at_0, 1.0)


def test_months_needed_interpolates_between_grid_points():
    table = pd.DataFrame({'scenario': 's', 'method': 'm', 'n': [10, 40, 160], 'mde_sd': [0.8, 0.4, 0.2],
                          'ratio': 1.0})
    out = months_needed(table, effects=(0.8, 0.5, 0.4, 0.3, 0.1)).set_index('effect_sd')
    assert out.months[0.8] == 10 and out.months[0.4] == 40
    assert out.months[0.3] == pytest.approx(40 * (0.4 / 0.3) ** 2)          # mde like 1 / sqrt(n)
    assert out.months_grid[0.5] == 40 and np.isnan(out.months[0.1])          # beyond the grid
    assert out.months[0.5] == pytest.approx(10 * (0.8 / 0.5) ** 2)


def test_mde_cell_reports_buys_at_the_level_2_theta(tiny_stock, monkeypatch):
    import stock
    ys = np.random.default_rng(0).normal(0.5, 1.0, size=(300, 24))
    np.savez_compressed(stock.path_of('L2 iid'), ys=ys, theta=0.5, theta_se=0.01, omega=np.nan, gamma_0=np.nan)
    rows = {r['method']: r for r in mde_cell('L2 iid', 24, methods=('naive',))}
    assert rows['naive']['buy_at_theta'] == pytest.approx((ys.mean(axis=1) - 1.2816 * ys.std(axis=1, ddof=1)
                                                            / np.sqrt(24) > 0).mean(), abs=0.01)
