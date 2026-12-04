"""Exploratory pipeline variants (scripts/ta_variants.py), on small synthetic panels only."""
import numpy as np
import pandas as pd
import pytest
import ta_variants
from config import Settings
from synthetic import PanelParams, simulate_panel
from ta_variants import ETA, VARIANTS, WIDE_ALPHAS, settings_of, unit

SETTINGS = Settings(preview_start=199601, preview_end=200412, window=24, validation_months=6)


def test_six_variants_are_frozen():
    assert list(VARIANTS) == ['half_scale', 'raw_target', 'top_bottom_20', 'exp_utility', 'wide_alphas', 'combined']
    assert ETA == 5.0 and WIDE_ALPHAS[0] == pytest.approx(1e-3) and WIDE_ALPHAS[-1] == pytest.approx(1e4)
    assert np.allclose(np.diff(np.log10(WIDE_ALPHAS)), 0.5)


def test_each_variant_changes_only_its_own_choices():
    base = Settings()
    for name, change in VARIANTS.items():
        s = settings_of(name)
        changed = {k for k, v in s.to_dict().items() if v != base.to_dict()[k]}
        assert changed == set(change) - {'book_fraction'}, name   # book_fraction 0.2 is the default value
    combined = settings_of('combined')
    assert (combined.feature_scale, combined.target, combined.book, combined.utility) == \
        ('half', 'raw', 'top_bottom', 'exp')
    assert combined.eta == ETA and combined.alphas == settings_of('wide_alphas').alphas


def test_units_divide_the_exponential_utility_by_eta():
    assert unit(Settings()) == 1.0 and unit(settings_of('exp_utility')) == ETA


def test_reference_check_accepts_the_committed_series_and_rejects_another(tmp_path, monkeypatch):
    panel, b, z = simulate_panel(PanelParams(n_stocks=30, start=199301, end=200412, n_baseline=5,
                                             n_additional=3), seed=1)
    monkeypatch.setattr(ta_variants, 'Settings', lambda: SETTINGS)   # the small settings play Settings()
    path = tmp_path / 'y_series.csv'
    out = ta_variants.final_run_y(panel, b, z, SETTINGS)
    out.to_csv(path, index=False)
    assert ta_variants.check_reference(panel, b, z, path) <= 1e-12
    out.assign(y=out.y + 1e-9).to_csv(path, index=False)
    with pytest.raises(SystemExit, match='no longer reproduces'):
        ta_variants.check_reference(panel, b, z, path)


def test_runs_the_whole_final_run_pipeline_for_every_variant(tmp_path):
    panel, baseline, additional = simulate_panel(PanelParams(n_stocks=40, start=199301, end=200412, n_baseline=8,
                                                             n_additional=6, corr_zb=0.3), seed=2)
    table = ta_variants.ta_variants(panel, baseline, additional, SETTINGS, tmp_path, 'test')
    assert list(table.variant) == list(VARIANTS)
    assert (table.ewc_low_bonferroni < table.ewc_low).all()
    assert table.p_value.between(0, 1).all() and table.holm_value.dtype == bool
    for name in VARIANTS:
        for output in ('y_series.csv', 'intervals.csv', 'outside.csv', 'states.csv', 'run.json'):
            assert (tmp_path / name / output).exists(), (name, output)
    # Under the exponential utility the summary is in return units: Y_t / eta.
    y = pd.read_csv(tmp_path / 'exp_utility' / 'y_series.csv').y
    assert table.set_index('variant').mean_y['exp_utility'] == pytest.approx(y.mean() / ETA)
    assert (tmp_path / 'variants.csv').exists() and (tmp_path / 'run.json').exists()
