"""Synthesis of the interval methods: dependence ratio, scenario table, scorecard, false claims, figures."""
import numpy as np
import pandas as pd
import pytest
from compare_methods import (
    METHODS,
    SCENARIOS,
    dependence_ratio,
    false_claims,
    ladder_table,
    plot_decisions,
    plot_ladder,
    plot_tradeoff,
    scorecard,
)
from simulate_y import YParams, simulate_y

KEYS = [m[0] for m in METHODS] + ['oracle']


def fake_results():
    """Coverage tables shaped like the real ones: method j has coverage 0.9 + j/100 and width (1 + j/10)
    times the oracle's, whose width is 2 at Level 1 and 4 at Level 2."""
    def rows(**keys):
        return [{**keys, 'method': key, 'coverage': 0.9 + j / 100 if key != 'oracle' else 0.95,
                 'mean_width': (1 + j / 10 if key != 'oracle' else 1.0) * (2 if 'n' in keys else 4),
                 'buy': 0.5, 'wrong_call': 0.0} for j, key in enumerate(KEYS)]
    level1 = pd.DataFrame([r for d in ('iid', 'full', 'strong_ar') for n in (50, 180) for r in rows(design=d, n=n)])
    level2 = pd.DataFrame([r for d in ('iid_market', 'iid', 'signal_1', 'signal_2') for r in rows(design=d)])
    ratios = {'iid_market': 1.1, 'iid': 1.2, 'signal_1': 10.0, 'signal_2': 13.6}
    return level1, level2, ratios


def test_dependence_ratio():
    iid = simulate_y(YParams(phi=0.0, vol_ratio=1.0, tail_df=None), 200, 3000, seed=0)
    ar = simulate_y(YParams(phi=0.5, vol_ratio=1.0, tail_df=None), 400, 3000, seed=1)
    assert dependence_ratio(iid) == pytest.approx(1.0, abs=0.08)
    assert dependence_ratio(ar) == pytest.approx(3.0, rel=0.1)     # (1 + phi) / (1 - phi), up to finite n
    with pytest.raises(ValueError):
        dependence_ratio(np.zeros(10))


def test_ladder_table_orders_by_dependence_and_scales_widths():
    table = ladder_table(*fake_results())
    assert len(table) == len(SCENARIOS) * len(KEYS)
    order = table.drop_duplicates('position').sort_values('position')
    assert list(order.ratio) == sorted(order.ratio)
    assert order.scenario.iloc[0] == 'L1 i.i.d.' and order.scenario.iloc[-1] == 'L2 persistent Z (s=2)'
    # Level 1 'full' has phi = 0.3, so Omega / gamma_0 = 1.3 / 0.7.
    assert table[table.design == 'full'].ratio.iloc[0] == pytest.approx(1.3 / 0.7)
    row = table[(table.scenario == 'L2 default') & (table.method == 'ewc_df4')].iloc[0]
    assert row.width_rel == pytest.approx(1 + 6 / 10)               # widths relative to the oracle
    assert (table[table.method == 'oracle'].width_rel == 1).all()


def test_ladder_table_rejects_missing_methods():
    level1, level2, ratios = fake_results()
    with pytest.raises(ValueError):
        ladder_table(level1[level1.method != 'ewc_df8'], level2, ratios)


def test_scorecard_ranges():
    level1, level2, _ = fake_results()
    card = scorecard(level1, level2).set_index('method')
    assert card.loc['Naive', 'L1 coverage min'] == pytest.approx(90.0)
    assert card.loc['EWC, 4 terms', 'L1 width max'] == pytest.approx(1.6)
    assert card.loc['Oracle (true variance)', 'L2 long width'] == pytest.approx(1.0)
    assert card.loc['Block bootstrap', 'L2 long coverage max'] == pytest.approx(93.0)


def test_false_claims_of_calibrated_intervals_are_about_two_and_a_half_percent():
    # i.i.d. normal series with true mean 0.3: after shifting to 0, a calibrated 95% interval lies above
    # 0 in about 2.5% of the series, whatever the methods' tuning.
    ys = 0.3 + np.random.default_rng(2).normal(size=(1500, 100))
    claims = false_claims(ys, theta=0.3)
    assert set(claims) == set(KEYS)
    for key in ('naive', 'ewc_df8', 'oracle'):
        assert claims[key] == pytest.approx(0.025, abs=0.012)


def test_figures_are_written(tmp_path):
    table = ladder_table(*fake_results())
    plot_ladder(table, tmp_path / 'ladder.pdf')
    plot_tradeoff(table, tmp_path / 'tradeoff.pdf')
    plot_decisions(table, {key: 0.03 for key in KEYS}, tmp_path / 'decisions.pdf')
    for name in ('ladder', 'tradeoff', 'decisions'):
        assert (tmp_path / f'{name}.pdf').stat().st_size > 0
