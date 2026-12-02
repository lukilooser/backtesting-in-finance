"""Part 0 diagnostics: dependence of Y_t and overlap of Z with B, and their reading rules."""
import numpy as np
import pandas as pd
import pytest
from config import Settings
from diagnostics import (
    REDUNDANT,
    dependence_regime,
    dependence_report,
    overlap_report,
    overlap_summary,
)
from simulate_y import YParams, simulate_y


def test_dependence_regimes():
    assert dependence_regime(1.0) == 'weak' and dependence_regime(2.0) == 'weak'
    assert dependence_regime(2.1) == 'moderate' and dependence_regime(4.0) == 'moderate'
    assert dependence_regime(4.1) == 'strong' and dependence_regime(7.0) == 'strong'   # 7 was moderate before 2 Dec.


@pytest.mark.parametrize(('phi', 'regime'), [(0.0, 'weak'), (0.5, 'moderate'), (0.85, 'strong')])
def test_dependence_ratio_tracks_the_truth(phi, regime):
    # Omega / gamma_0 = (1 + phi) / (1 - phi): 1, 3 and 12.3. The EWC ratio is unbiased up to small n
    # effects but noisy (8 terms), so the check is on the median over series.
    ys = simulate_y(YParams(phi=phi, vol_ratio=1.0, tail_df=None), n=180, n_series=200, seed=2)
    reports = [dependence_report(y, Settings()) for y in ys]
    median = np.median([r['ratio_ewc'] for r in reports])
    assert median == pytest.approx((1 + phi) / (1 - phi), rel=0.25)
    assert pd.Series([r['regime'] for r in reports]).mode()[0] == regime
    assert np.median([r['acf_1'] for r in reports]) == pytest.approx(phi, abs=0.06)


def test_dependence_report_contents_and_checks():
    y = simulate_y(YParams(), n=180, n_series=1, seed=3)[0]
    report = dependence_report(y, Settings())
    assert {'acf_1', 'acf_6', 'ratio_ewc', 'ratio_hac_andrews', 'regime', 'reading'} <= set(report)
    with pytest.raises(ValueError):
        dependence_report(np.full(50, 0.3), Settings())


def overlap_panel(c, n_stocks=200, seed=0):
    """Preview-only panel: two baseline features and two additional ones, z1 = c b1 + noise (multiple
    correlation about c after ranking), z2 independent of B; 20% of z1 missing."""
    rng = np.random.default_rng(seed)
    months = [y * 100 + m for y in range(2000, 2020) for m in range(1, 13)]
    rows = len(months) * n_stocks
    b1, b2, noise, z2 = rng.normal(size=(4, rows))
    z1 = c * b1 + np.sqrt(1 - c ** 2) * noise
    z1[rng.random(rows) < 0.2] = np.nan
    return pd.DataFrame({'permno': np.tile(np.arange(n_stocks), len(months)),
                         'yyyymm': np.repeat(months, n_stocks), 'b1': b1, 'b2': b2, 'z1': z1, 'z2': z2,
                         'target_ret_1m': rng.normal(size=rows)})


@pytest.mark.parametrize('c', [0.3, 0.9])
def test_overlap_recovers_the_correlation(c):
    table = overlap_report(overlap_panel(c), ['b1', 'b2'], ['z1', 'z2'], Settings()).set_index('feature')
    assert table.multiple_corr['z1'] == pytest.approx(c, abs=0.04)   # ranks shrink correlations slightly
    assert table.multiple_corr['z2'] < 0.05
    assert table.present['z1'] == pytest.approx(0.8, abs=0.01)


def test_overlap_uses_features_only():
    panel = overlap_panel(0.6)
    scrambled = panel.assign(target_ret_1m=np.random.default_rng(9).normal(size=len(panel)))
    settings = Settings()
    assert overlap_report(panel, ['b1', 'b2'], ['z1', 'z2'], settings).equals(
        overlap_report(scrambled, ['b1', 'b2'], ['z1', 'z2'], settings))


def test_overlap_summary_rule():
    redundant = pd.DataFrame({'feature': list('abc'), 'present': 1.0, 'multiple_corr': [0.85, 0.9, 0.95]})
    partial = pd.DataFrame({'feature': list('abc'), 'present': 1.0, 'multiple_corr': [0.2, 0.5, 0.95]})
    assert overlap_summary(redundant)['redundant'] and overlap_summary(redundant)['median_multiple_corr'] == 0.9
    assert not overlap_summary(partial)['redundant']
    assert overlap_summary(partial)['share_above_threshold'] == pytest.approx(1 / 3)
    assert REDUNDANT == 0.8
