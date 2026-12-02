"""Preview length (Part 0 point 21): minimum months of the synthetic study and the shorter-preview table."""
import numpy as np
import pandas as pd
import pytest
from config import Settings
from inference import ewc_ci, self_normalised_ci
from preview_length import (
    LEVEL,
    MINIMUM_MONTHS,
    coverage_by_length,
    minimum_for,
    minimum_months,
    preview_table,
)
from simulate_y import YParams, simulate_y


def test_the_study_uses_the_final_rule():
    # Part 0 (amended): one-sided 90% lower bounds, the same level as Settings().
    assert LEVEL == Settings().confidence == 0.90 and Settings().sided == 'lower'


def test_minimum_months_needs_coverage_at_every_larger_n():
    table = pd.DataFrame({'n': [12, 24, 36, 48], 'method': 'ewc_df8', 'coverage': [0.80, 0.90, 0.87, 0.89]})
    assert minimum_months(table) == 48            # 24 is reliable but 36 is not, so the answer is 48
    assert minimum_months(table, threshold=0.95) is None
    assert minimum_months(table, threshold=0.70) == 12


def test_minimum_for_uses_the_smallest_design_at_least_as_dependent():
    assert MINIMUM_MONTHS == {2.0: 48, 4.0: 90, 7.0: 180}
    assert minimum_for(1.0) == 48 and minimum_for(2.0) == 48
    assert minimum_for(2.5) == 90 and minimum_for(4.0) == 90
    assert minimum_for(6.9) == 180
    assert minimum_for(7.5) is None               # strong dependence: no length guaranteed


def test_coverage_by_length_is_close_to_90_percent_for_the_main_bound():
    table = coverage_by_length(YParams(phi=0.0, vol_ratio=1.0, tail_df=None), n_grid=(120,), n_rep=1500,
                               methods=('ewc_df8', 'oracle'))
    assert table.set_index('method').coverage['ewc_df8'] == pytest.approx(0.90, abs=0.025)
    assert set(table.columns) == {'n', 'method', 'coverage', 'mc_se'}


def test_preview_table_recomputes_the_bounds_on_the_last_months():
    y = simulate_y(YParams(phi=0.3), n=180, n_series=1, seed=4)[0]
    dates = 200501 + np.arange(180)
    table = pd.DataFrame(preview_table(y, dates, Settings(), ratio=1.5)).set_index('measured_months')
    assert list(table.index) == [12, 24, 60, 120, 180]
    assert table.preview_years[60] == pytest.approx(10.0) and table.preview_years[180] == pytest.approx(20.0)
    for n in (12, 60, 180):
        assert table.ewc_low[n] == pytest.approx(ewc_ci(y[-n:], df=8, level=0.90, sided='lower').low)
        assert table.self_norm_low[n] == pytest.approx(self_normalised_ci(y[-n:], 0.90, 'lower').low)
        assert table.first_month[n] == dates[-n] and table.last_month[n] == dates[-1]
    assert list(table.reliable) == [False, False, True, True, True]          # ratio 1.5: from 48 months
    strong = preview_table(y, dates, Settings(), ratio=9.0)
    assert not strong.reliable.any()
    short = preview_table(y[:84], dates[:84], Settings(), ratio=1.5)
    assert list(short.measured_months) == [12, 24, 60]                       # lengths above n are skipped


def test_preview_table_reports_the_mde_of_each_length_from_the_whole_series():
    """Point 22: mde80(n) = (t_0.90 + t_0.80) sqrt(Omega_hat / n) with Omega_hat from all the months, so it
    falls like 1 / sqrt(n) across the table."""
    y = simulate_y(YParams(phi=0.3), n=180, n_series=1, seed=4)[0]
    table = preview_table(y, 200501 + np.arange(180), Settings(), ratio=1.5).set_index('measured_months')
    assert table.mde80[12] == pytest.approx(table.mde80[180] * np.sqrt(180 / 12))
    assert table.mde80_sd[180] == pytest.approx(table.mde80[180] / y.std(ddof=1))
    omega = 180 * ewc_ci(y, df=8).se ** 2
    assert table.mde80[180] == pytest.approx((1.397 + 0.889) * np.sqrt(omega / 180), rel=2e-3)


def test_power_report_gives_the_months_needed_for_each_improvement():
    from preview_length import power_report
    y = simulate_y(YParams(phi=0.3), n=180, n_series=1, seed=4)[0]
    report = power_report(y, Settings())
    assert report['n'] == 180 and report['mde80'] > 0
    needed = report['months_needed']
    assert needed['0.1 sd'] == pytest.approx(4 * needed['0.2 sd'])            # n scales like 1 / d^2
    # At the mde of the whole series, exactly the 180 measured months are needed.
    d = report['mde80_sd']
    assert (report['factor'] * np.sqrt(report['omega_ewc']) / (d * report['sd_y'])) ** 2 == pytest.approx(180)
