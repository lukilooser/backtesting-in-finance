"""Exploratory tuning variants (scripts/tuning_variants.py), on small synthetic panels only."""
import sys

import pandas as pd
import pytest
import tuning_variants
from config import Settings
from synthetic import PanelParams, simulate_panel
from ta_variants import WIDE_ALPHAS
from tuning_variants import OLS_ALPHA, VARIANTS, settings_of

SETTINGS = Settings(preview_start=199601, preview_end=200412, window=24, validation_months=6)


def test_four_variants_are_frozen_and_change_only_the_penalty_choice():
    assert list(VARIANTS) == ['tune_book', 'tune_rank_ic', 'tune_book_wide', 'ols']
    base = Settings().to_dict()
    for name, change in VARIANTS.items():
        changed = {k for k, v in settings_of(name).to_dict().items() if v != base[k]}
        assert changed == set(change) <= {'tuning', 'alphas'}, name
    assert settings_of('tune_book_wide').alphas == tuple(float(a) for a in WIDE_ALPHAS)
    assert settings_of('ols').alphas == (OLS_ALPHA,) and settings_of('ols').tuning == 'mse'


def test_real_run_stops_if_its_output_exists_or_scripts_have_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning_variants, 'RESULTS', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['tuning_variants.py', '--real'])
    (tmp_path / 'tuning_variants').mkdir()
    with pytest.raises(SystemExit, match='already been run'):
        tuning_variants.main()
    (tmp_path / 'tuning_variants').rmdir()
    monkeypatch.setattr(tuning_variants, 'git_state', lambda: ('a' * 40, True))
    with pytest.raises(SystemExit, match='uncommitted changes'):
        tuning_variants.main()
    assert not (tmp_path / 'tuning_variants').exists()


def test_runs_the_whole_final_run_pipeline_for_every_variant(tmp_path):
    panel, baseline, additional = simulate_panel(PanelParams(n_stocks=40, start=199301, end=200412, n_baseline=8,
                                                             n_additional=6, corr_zb=0.3), seed=2)
    table = tuning_variants.tuning_variants(panel, baseline, additional, SETTINGS, tmp_path, 'test')
    assert list(table.variant) == list(VARIANTS)
    assert (table.ewc_low_bonferroni < table.ewc_low).all()
    assert table.p_value.between(0, 1).all() and table.holm_value.dtype == bool
    for name in VARIANTS:
        for output in ('y_series.csv', 'intervals.csv', 'outside.csv', 'states.csv', 'run.json'):
            assert (tmp_path / name / output).exists(), (name, output)
    ols = pd.read_csv(tmp_path / 'ols' / 'y_series.csv')
    assert set(ols.alpha0) == set(ols.alpha1) == {OLS_ALPHA}
    row = table.set_index('variant').loc['ols']
    assert row.alpha0_at_min == row.alpha1_at_min == row.alpha1_at_max == 1.0
    assert (tmp_path / 'variants.csv').exists() and (tmp_path / 'run.json').exists()
