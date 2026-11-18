"""Market states (Part 5, statement 3.3.2): conditional means, their intervals, and the state definition."""
import numpy as np
import pandas as pd
import pytest
from inference import hac_ci, self_normalised_ci
from states import (
    halves,
    market_volatility,
    state_intervals,
    state_means,
    volatility_states,
)

Y = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
STATE = np.array(['low', 'low', 'low', 'high', 'high', 'high'])


def test_state_means_by_hand():
    table = state_means(Y, STATE, labels=('low', 'high')).set_index('state')
    assert list(table.index) == ['low', 'high', 'high - low']
    assert table.estimate['low'] == pytest.approx(2.0)
    assert table.estimate['high'] == pytest.approx(11.0)
    assert table.estimate['high - low'] == pytest.approx(9.0)
    assert list(table.n_obs) == [3, 3, 6]
    assert (table.low < table.estimate).all() and (table.estimate < table.high).all()


def test_a_single_state_is_the_plain_mean():
    """One state covering every date: psi = Y - Y_bar, so the intervals are those of Part 2-3 exactly."""
    y = np.random.default_rng(0).normal(size=60).cumsum()
    everywhere = np.full(60, 'all')
    (_, sn), = state_intervals(y, everywhere, method='self_norm').values()
    (_, hac), = state_intervals(y, everywhere, method='hac', k=3).values()
    assert np.allclose(sn, self_normalised_ci(y))
    assert np.allclose(hac, hac_ci(y, k=3))


def test_influence_keeps_the_calendar_order():
    """Swapping two dates of different states changes the interval (dependence is in calendar time),
    but not the estimates."""
    y = np.sin(np.arange(40) / 3.0)
    state = np.where(np.arange(40) % 4 < 2, 'low', 'high')
    swapped = np.arange(40)
    swapped[[5, 6]] = swapped[[6, 5]]
    a = state_intervals(y, state, ('low', 'high'))
    b = state_intervals(y[swapped], state[swapped], ('low', 'high'))
    assert a['high'][1].estimate == pytest.approx(b['high'][1].estimate)
    assert a['high'][1].width != pytest.approx(b['high'][1].width)


def test_rare_state_gives_missing_intervals():
    state = np.array(['low'] * 5 + ['high'])
    out = state_intervals(Y, state, ('low', 'high'))
    assert out['high'][0] == 1 and np.isnan(out['high'][1].low)
    assert np.isnan(out['high - low'][1].estimate)
    assert np.isfinite(out['low'][1].low)


def test_input_checks():
    with pytest.raises(ValueError):
        state_intervals(Y, STATE[:-1])
    with pytest.raises(ValueError):
        state_intervals(Y, STATE, method='bootstrap')


def tiny_panel(months=18, stocks=2, seed=0):
    yyyymm = [int(p.strftime('%Y%m')) for p in pd.period_range('2000-01', periods=months, freq='M')]
    rng = np.random.default_rng(seed)
    return pd.DataFrame({'permno': np.tile(np.arange(stocks), months), 'yyyymm': np.repeat(yyyymm, stocks),
                         'target_ret_1m': rng.normal(0, 0.05, months * stocks)})


def test_market_volatility_by_hand():
    panel = tiny_panel()
    market = panel.groupby('yyyymm').target_ret_1m.mean().to_numpy()
    vol = market_volatility(panel, window=3)
    # Formation month 2000-06 (6th month): realised market returns are rows 2000-03..2000-05.
    assert vol[200006] == pytest.approx(np.std(market[2:5], ddof=1))
    assert vol.iloc[:3].isna().all() and vol.iloc[3:].notna().all()


@pytest.mark.parametrize('month', [200005, 200010])
def test_market_volatility_has_no_look_ahead(month):
    """Scrambling every return recorded at or after formation month s leaves the volatility up to s unchanged."""
    panel = tiny_panel()
    scrambled = panel.copy()
    later = scrambled.yyyymm >= month
    scrambled.loc[later, 'target_ret_1m'] = np.random.default_rng(9).normal(0, 1, later.sum())
    a, b = market_volatility(panel, window=3), market_volatility(scrambled, window=3)
    pd.testing.assert_series_equal(a[a.index <= month], b[b.index <= month])


def test_threshold_uses_only_the_months_before_the_preview():
    vol = pd.Series(np.arange(1.0, 41.0), index=200001 + np.arange(40))  # index only needs to be ordered
    vol.iloc[0] = np.nan
    labels, threshold = volatility_states(vol, preview_start=200021, min_history=12)
    assert threshold == pytest.approx(np.median(np.arange(2.0, 21.0)))   # months 200002..200020
    changed = vol.copy()
    changed[changed.index >= 200021] *= 100
    assert volatility_states(changed, preview_start=200021, min_history=12)[1] == threshold
    assert pd.isna(labels.iloc[0]) and labels.iloc[1] == 'low' and labels.iloc[-1] == 'high'
    with pytest.raises(ValueError):
        volatility_states(vol, preview_start=200005, min_history=12)


def test_halves():
    assert list(halves(5)) == ['earlier', 'earlier', 'later', 'later', 'later']
