"""Half-scale features with the penalty put back on the same footing (scripts/half_scale_fair.py)."""
import numpy as np
import pandas as pd
import pytest
import ta_variants
from config import Settings
from half_scale_fair import FACTOR, fair_settings, half_scale_fair
from pipeline import rank_normalise, ridge_path
from synthetic import PanelParams, simulate_panel

SETTINGS = Settings(preview_start=199601, preview_end=200412, window=24, validation_months=6)


def test_fair_settings_change_only_the_scale_and_divide_the_grid_by_12():
    base, fair = Settings(), fair_settings()
    assert FACTOR == 12.0 and fair.feature_scale == 'half'
    np.testing.assert_allclose(fair.alphas, np.asarray(base.alphas) / 12)
    changed = {k for k, v in fair.to_dict().items() if v != base.to_dict()[k]}
    assert changed == {'feature_scale', 'alphas'}


def test_the_two_scales_differ_by_one_factor_per_month():
    rng = np.random.default_rng(0)
    panel = pd.DataFrame({'yyyymm': np.repeat([1, 2], [50, 80]), 'f': rng.standard_normal(130)})
    unit = rank_normalise(panel, ['f'], 'unit_variance').f
    half = rank_normalise(panel, ['f'], 'half').f
    n = panel.groupby('yyyymm').f.transform('count')
    np.testing.assert_allclose(unit, half * np.sqrt(12) * (n - 1) / n, atol=1e-12)


def test_ridge_on_scaled_features_with_the_scaled_penalty_fits_the_same():
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((300, 6)), rng.standard_normal(300)
    alphas, k = np.logspace(-3, 2, 11), 3.3
    c0, b0 = ridge_path(x, y, alphas)
    c1, b1 = ridge_path(x / k, y, alphas / k ** 2)
    np.testing.assert_allclose(c0 + x @ b0, c1 + (x / k) @ b1, atol=1e-10)


def test_runs_the_final_run_pipeline_and_compares_with_the_reference(tmp_path):
    panel, b, z = simulate_panel(PanelParams(n_stocks=60, start=199301, end=200412, n_baseline=6, n_additional=4,
                                             corr_zb=0.3), seed=4)
    reference = tmp_path / 'reference.csv'
    ta_variants.final_run_y(panel, b, z, SETTINGS).to_csv(reference, index=False)
    table, meta = half_scale_fair(panel, b, z, SETTINGS, tmp_path / 'out', 'test', reference)
    assert list(table.variant) == ['half_scale_fair']
    assert (tmp_path / 'out' / 'half_scale_fair' / 'y_series.csv').exists()
    gap = meta['gap_to_final_run']
    assert gap['corr_y'] > 0.9 and gap['mean_y_reference'] == pytest.approx(pd.read_csv(reference).y.mean())
