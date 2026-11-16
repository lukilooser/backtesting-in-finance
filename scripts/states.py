"""Value of Z across market states (statement, Section 3.3.2): theta(s) = E[Y_t | S_t = s].

Run: pixi run python scripts/states.py [--synthetic]     (after pipeline.py on the same source)
     -> data/results/states_<source>.csv
In code: state_means(y, state, labels=('low', 'high'))   ->  one row per state, plus 'high - low'

States use only information available before trading at t, and thresholds fixed before looking at
Y_t. Here S_t = 'high' if the trailing 12-month volatility of the equal-weighted market return, known
at the end of formation month t, exceeds its median over the months BEFORE the preview, else 'low'.
The same function compares the earlier and later halves of the preview (statement: "whether recent
and earlier preview portions agree").

Estimation: theta_hat(s) is the mean of Y_t over the dates in state s. Its influence series
    psi_t(s) = 1{S_t = s} (Y_t - theta_hat(s)) / p_hat(s),     p_hat(s) = share of dates in state s,
is zero outside the state and keeps the calendar order, so HAC or self-normalisation applied to it
(inference.influence_ci) accounts for the dependence of Y_t and for the persistence of the state.
The difference theta(high) - theta(low) uses psi(high) - psi(low).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from inference import Interval, influence_ci

ROOT = Path(__file__).resolve().parents[1]
MISSING = Interval(np.nan, np.nan, np.nan, np.nan)


def state_intervals(y, state, labels=None, method='self_norm', k=None, level=0.95, min_obs=2):
    """{label: (n_obs, Interval)} for each state, plus '<second> - <first>' when there are two labels.

    `y` and `state` are chronological arrays of the same length. A state with fewer than min_obs dates
    gets an all-NaN interval (its mean is not estimable), and so does the difference.
    """
    y = np.asarray(y, dtype=float)
    state = np.asarray(state)
    if y.shape != state.shape or y.ndim != 1:
        raise ValueError(f'y and state must be 1-D of the same length, got {y.shape} and {state.shape}')
    labels = tuple(sorted(set(state.tolist()))) if labels is None else tuple(labels)
    out, parts = {}, {}
    for label in labels:
        inside = state == label
        count = int(inside.sum())
        if count < min_obs:
            out[label] = (count, MISSING)
            continue
        estimate = y[inside].mean()
        psi = np.where(inside, y - estimate, 0.0) / (count / len(y))
        parts[label] = (estimate, psi)
        out[label] = (count, influence_ci(estimate, psi, method, k, level))
    if len(labels) == 2:
        first, second = labels
        name = f'{second} - {first}'
        if first in parts and second in parts:
            estimate = parts[second][0] - parts[first][0]
            out[name] = (len(y), influence_ci(estimate, parts[second][1] - parts[first][1], method, k, level))
        else:
            out[name] = (len(y), MISSING)
    return out


def state_means(y, state, labels=None, method='self_norm', k=None, level=0.95, min_obs=2):
    """state_intervals() as a table: state, n_obs, estimate, low, high, width."""
    rows = [{'state': name, 'n_obs': count, 'estimate': ci.estimate, 'low': ci.low, 'high': ci.high,
             'width': ci.width}
            for name, (count, ci) in state_intervals(y, state, labels, method, k, level, min_obs).items()]
    return pd.DataFrame(rows)


def market_volatility(panel, window=12):
    """Trailing volatility of the equal-weighted market return, per formation month (Series by yyyymm).

    Row yyyymm = s holds the return of month s + 1, so at the end of formation month s the realised
    market returns are those of rows up to s - 1. The value at s is the sd of rows s - window, ..., s - 1:
    no information from after the trade. Months must be consecutive, as in the panels of this project.
    """
    market = panel.groupby('yyyymm').target_ret_1m.mean().sort_index()
    return market.shift(1).rolling(window).std()


def volatility_states(volatility, preview_start, quantile=0.5, min_history=12):
    """('high' / 'low' Series, threshold): the threshold is a quantile of the volatility over the months
    BEFORE the preview only, so it is fixed before any Y_t is seen. Months without a volatility get NaN."""
    history = volatility[volatility.index < preview_start].dropna()
    if len(history) < min_history:
        raise ValueError(f'only {len(history)} months of volatility before the preview, need {min_history}')
    threshold = float(history.quantile(quantile))
    labels = pd.Series(np.where(volatility > threshold, 'high', 'low'), index=volatility.index, dtype=object)
    labels[volatility.isna()] = np.nan
    return labels, threshold


def halves(n):
    """'earlier' for the first n // 2 dates, 'later' for the rest."""
    return np.where(np.arange(n) < n // 2, 'earlier', 'later')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--synthetic', action='store_true', help='use data/synthetic instead of data/monthly')
    source = 'synthetic' if parser.parse_args().synthetic else 'monthly'
    settings = Settings()

    from pipeline import load_data
    panel = load_data(ROOT / 'data' / source)[0]
    path = ROOT / 'data' / 'results' / f'y_series_{source}.csv'
    if not path.exists():
        raise SystemExit(f'{path} is missing: run pipeline.py first')
    out = pd.read_csv(path)

    labels, threshold = volatility_states(market_volatility(panel), settings.preview_start)
    state = labels.reindex(out.yyyymm).to_numpy()
    if pd.isna(state).any():
        raise SystemExit('some evaluation months have no trailing volatility')
    tables = []
    for split, values, order in [('volatility', state, ('low', 'high')),
                                 ('halves', halves(len(out)), ('earlier', 'later'))]:
        for method, k in [('self_norm', None), ('hac', 'andrews')]:
            tables.append(state_means(out.y.to_numpy(), values, order, method, k).assign(split=split, method=method))
    table = pd.concat(tables, ignore_index=True)[['split', 'method', 'state', 'n_obs', 'estimate', 'low', 'high',
                                                  'width']]
    target = ROOT / 'data' / 'results' / f'states_{source}.csv'
    table.to_csv(target, index=False)
    print(f'Volatility threshold (median before {settings.preview_start}): {threshold:.4f}')
    print(table.round(5).to_string(index=False))
    print(f'Saved {target.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
