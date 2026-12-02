"""Exploratory feature splits (scripts/feature_splits.py), on small synthetic panels only."""
import sys

import feature_splits
import numpy as np
import pytest
from config import Settings
from feature_splits import CONSERVATIVE, SPLITS, holm, one_sided_p_value, resolve
from inference import ewc_ci
from synthetic import PanelParams, simulate_panel

SETTINGS = Settings(preview_start=199601, preview_end=200412, window=24, validation_months=6)


def test_four_splits_are_frozen():
    assert SPLITS == {'analyst': ('price', ['Analyst']), 'event': ('price', ['Event']),
                      'small_b': ('conservative', ['Analyst']), 'small_b_all': ('conservative', ['Analyst', 'Event'])}
    assert CONSERVATIVE == ['Size', 'Mom12m', 'STreversal', 'LRreversal', 'IdioVol3F', 'Beta', 'MaxRet', 'High52']


def test_resolve_picks_the_groups_and_rejects_unknown_conservative_features():
    groups = {'Analyst': ['a1', 'a2'], 'Event': ['e1']}
    assert resolve('event', ['b1', 'b2'], groups) == (['b1', 'b2'], ['e1'])
    assert resolve('small_b_all', ['b1', 'b2'], groups, ['b2']) == (['b2'], ['a1', 'a2', 'e1'])
    with pytest.raises(ValueError, match='conservative'):
        resolve('small_b', ['b1'], groups, ['missing'])


def test_p_value_agrees_with_the_one_sided_ewc_bound():
    rng = np.random.default_rng(0)
    for shift in (-0.3, 0.0, 0.15, 0.3, 0.6):
        y = shift + rng.standard_normal(120)
        bound = ewc_ci(y, df=8, level=0.90, sided='lower').low
        assert (one_sided_p_value(y, 8) <= 0.10) == (bound > 0)


def test_holm_steps_down():
    assert holm({'a': 0.01, 'b': 0.04, 'c': 0.20, 'd': 0.03}) == {'a': True, 'd': True, 'b': True, 'c': False}
    assert holm({'a': 0.03, 'b': 0.01, 'c': 0.5, 'd': 0.5}) == {'b': True, 'a': True, 'c': False, 'd': False}
    assert holm({'a': 0.04, 'b': 0.01, 'c': 0.5, 'd': 0.5}) == {'b': True, 'a': False, 'c': False, 'd': False}


def test_runs_the_whole_final_run_pipeline_for_every_split(tmp_path):
    panel, baseline, additional = simulate_panel(PanelParams(n_stocks=40, start=199301, end=200412, n_baseline=8,
                                                             n_additional=6, corr_zb=0.3), seed=2)
    groups = {'Analyst': additional[:4], 'Event': additional[4:]}
    table = feature_splits.feature_splits(panel, baseline, groups, SETTINGS, tmp_path, 'test', baseline[:3])
    assert list(table.split) == list(SPLITS)
    assert table.set_index('split').n_additional.to_dict() == {'analyst': 4, 'event': 2, 'small_b': 4,
                                                               'small_b_all': 6}
    assert table.set_index('split').n_baseline.to_dict() == {'analyst': 8, 'event': 8, 'small_b': 3,
                                                             'small_b_all': 3}
    assert (table.ewc_low_bonferroni < table.ewc_low).all()
    for name in SPLITS:
        for output in ('y_series.csv', 'intervals.csv', 'outside.csv', 'states.csv', 'run.json'):
            assert (tmp_path / name / output).exists(), (name, output)
        assert len((tmp_path / name / 'y_series.csv').read_text().splitlines()) == SETTINGS.n_eval + 1
    assert (tmp_path / 'splits.csv').exists() and (tmp_path / 'run.json').exists()


def test_real_mode_refuses_twice_or_from_uncommitted_scripts(tmp_path, monkeypatch):
    def no_real_data(*args, **kwargs):
        raise AssertionError('the real data must not be read in the tests')

    monkeypatch.setattr(feature_splits, 'load_data', no_real_data)
    monkeypatch.setattr(feature_splits, 'RESULTS', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['feature_splits.py', '--real'])
    (tmp_path / 'feature_splits').mkdir()
    with pytest.raises(SystemExit, match='already been run'):
        feature_splits.main()
    (tmp_path / 'feature_splits').rmdir()
    monkeypatch.setattr(feature_splits, 'git_state', lambda: ('abc', True))
    with pytest.raises(SystemExit, match='uncommitted'):
        feature_splits.main()
