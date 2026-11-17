"""Rolling ridge pipeline: paired utility differences Y_t with and without the additional features.

Run: pixi run python scripts/pipeline.py              (real data, data/monthly)
     pixi run python scripts/pipeline.py --synthetic  (fake data in data/synthetic)
Choices (window, preview, portfolio, costs, utility) live in config.Settings.
Output: data/results/y_series_<source>.csv with one row per evaluation date, and
        data/results/y_series_<source>.json with the settings and feature lists that produced it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from inference import (
    andrews_lag,
    bootstrap_ci,
    hac_ci,
    naive_ci,
    newey_west_lag,
    rule_block_length,
    self_normalised_ci,
)

ROOT = Path(__file__).resolve().parents[1] / 'data'


def load_data(data_dir):
    """Read only the keys, outcome and selected features; return the panel and both feature lists.

    `baseline` (B_t) and `additional` (Z_t) are lists of column names, read from feature_groups.json.
    """
    groups = json.loads((data_dir / 'feature_groups.json').read_text())
    baseline, additional = groups['baseline'], groups['additional']
    columns = ['permno', 'yyyymm', 'target_date', 'target_ret_1m'] + baseline + additional
    panel = pd.read_parquet(data_dir / 'panel.parquet', columns=columns)
    panel[baseline + additional] = panel[baseline + additional].astype(float)
    panel['target_ret_1m'] = panel.target_ret_1m.astype(float)
    return panel, baseline, additional


def rank_normalise(panel, features):
    """Cross-sectional ranks per month, scaled to mean 0 and variance about 1; missing -> 0.

    Puts all features on the same scale before ridge. Uses only stocks of the same month,
    so it needs no fitting and cannot leak future information.
    """
    # Month by month, rank each feature in percent: 1/N for the smallest, 1 for the largest.
    ranks = panel.groupby('yyyymm')[features].rank(pct=True)
    counts = panel.groupby('yyyymm')[features].transform('count')  # non-missing values per month
    # Map ranks 1/N..1 onto a centred uniform, then scale by sqrt(12) for unit variance.
    centred = (ranks - 0.5 * (1 + 1 / counts)) * np.sqrt(12)
    return centred.fillna(0.0)


def by_month(panel, baseline, additional):
    """Split the panel into per-month arrays: X^(0) = B_t and X^(1) = (B_t, Z_t)."""
    x = rank_normalise(panel, baseline + additional)
    months = {}
    for month, rows in panel.groupby('yyyymm').groups.items():
        ret = panel.loc[rows, 'target_ret_1m'].to_numpy()
        months[month] = {
            'permno': panel.loc[rows, 'permno'].to_numpy(),
            'target_date': panel.loc[rows[0], 'target_date'],
            'x0': x.loc[rows, baseline].to_numpy(),
            'x1': x.loc[rows, baseline + additional].to_numpy(),
            'ret': ret,
            # Training target: return in excess of the month's cross-sectional mean.
            'y': ret - np.nanmean(ret) if np.isfinite(ret).any() else ret,
        }
    return months


def ridge_path(x, y, alphas):
    """Ridge coefficients for every alpha at once (closed form through one SVD).

    Minimises (1/N) ||y - c - X b||^2 + alpha ||b||^2 with an unpenalised intercept c.
    Returns the intercepts (A,) and coefficients (p, A) for the A values of alpha.
    """
    x_mean, y_mean = x.mean(axis=0), y.mean()
    u, s, vt = np.linalg.svd(x - x_mean, full_matrices=False)
    # b(alpha) = V diag(s / (s^2 + N alpha)) U' y
    shrink = s[:, None] / (s[:, None] ** 2 + len(y) * alphas[None, :])
    coef = vt.T @ (shrink * (u.T @ (y - y_mean))[:, None])
    return y_mean - x_mean @ coef, coef


def fit(train, key, settings):
    """Tune alpha on the last validation months of the window, then refit on the whole window.

    `train` is the list of per-month dicts for t-l, ..., t-1 in chronological order and
    `key` selects the features: 'x0' (baseline) or 'x1' (baseline + additional).
    """
    def stack(part):
        x = np.vstack([m[key] for m in part])
        y = np.concatenate([m['y'] for m in part])
        keep = np.isfinite(y)  # stocks without an observed next-month return are not labels
        return x[keep], y[keep]

    alphas = np.asarray(settings.alphas)
    x_fit, y_fit = stack(train[:-settings.validation_months])
    x_val, y_val = stack(train[-settings.validation_months:])
    intercept, coef = ridge_path(x_fit, y_fit, alphas)
    mse = ((y_val[:, None] - intercept - x_val @ coef) ** 2).mean(axis=0)
    alpha = alphas[np.argmin(mse)]

    x_all, y_all = stack(train)
    intercept, coef = ridge_path(x_all, y_all, np.array([alpha]))
    return intercept[0], coef[:, 0], alpha


def portfolio(prediction, permno):
    """Rank-weighted long-short weights on every stock of the month.

    Highest predicted return gets the largest positive weight, lowest the largest negative one.
    Centred ranks are scaled so the long side sums to +1 and the short side to -1.
    """
    order = np.argsort(prediction)
    weights = pd.Series(0.0, index=permno)
    centred = np.argsort(order) - (len(prediction) - 1) / 2
    weights[:] = 2 * centred / np.abs(centred).sum()
    return weights


def utility(q, settings):
    """Utility of net returns q: log(1 + q) or -exp(-eta q), as chosen in the settings."""
    q = np.asarray(q, dtype=float)
    if settings.utility == 'log':
        if np.any(q <= -1):
            raise ValueError('log utility needs net returns above -1')
        return np.log1p(q)
    if settings.utility == 'exp':
        return -np.exp(-settings.eta * q)
    raise ValueError(f'Unknown utility {settings.utility!r}')


def run(months, settings):
    """Roll through the preview: train on t-l..t-1, trade at t, record Q_t^(0), Q_t^(1) and Y_t."""
    calendar = sorted(m for m in months if settings.preview_start <= m <= settings.preview_end)
    if len(calendar) != settings.preview_months:
        raise ValueError('Missing months inside the preview window')

    # Previous weights of each model, for the turnover cost. Note that this state links
    # neighbouring dates, which the dependence analysis of Y_t must allow for.
    previous = {'x0': pd.Series(dtype=float), 'x1': pd.Series(dtype=float)}
    rows = []
    for i in range(settings.window, len(calendar)):
        train = [months[m] for m in calendar[i - settings.window:i]]
        now = months[calendar[i]]
        # A held stock without a next-month return (e.g. delisted) earns 0: we cannot drop it
        # in advance without using future information.
        realised = np.nan_to_num(now['ret'], nan=0.0)
        row = {'yyyymm': calendar[i], 'target_date': now['target_date'],
               'n_stocks': len(realised), 'n_missing_ret': int(np.isnan(now['ret']).sum())}
        for j, key in enumerate(['x0', 'x1']):
            intercept, coef, alpha = fit(train, key, settings)
            w = portfolio(intercept + now[key] @ coef, now['permno'])
            # Trading cost on the change in holdings (previous weights, not drifted).
            turnover = w.sub(previous[key], fill_value=0.0).abs().sum()
            q = w.to_numpy() @ realised - settings.cost_bps / 1e4 * turnover
            row |= {f'q{j}': q, f'alpha{j}': alpha, f'turnover{j}': turnover}
            previous[key] = w
        rows.append(row)

    out = pd.DataFrame(rows)
    out['y'] = utility(out.q1.to_numpy(), settings) - utility(out.q0.to_numpy(), settings)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--synthetic', action='store_true', help='use data/synthetic instead of data/monthly')
    source = 'synthetic' if parser.parse_args().synthetic else 'monthly'
    settings = Settings()

    panel, baseline, additional = load_data(ROOT / source)
    print(f'{len(panel):,} stock-months; {len(baseline)} baseline and {len(additional)} additional features',
          flush=True)
    out = run(by_month(panel, baseline, additional), settings)

    (ROOT / 'results').mkdir(exist_ok=True)
    path = ROOT / 'results' / f'y_series_{source}.csv'
    out.to_csv(path, index=False)
    meta = {'source': source, 'settings': settings.to_dict(), 'baseline': baseline, 'additional': additional}
    path.with_suffix('.json').write_text(json.dumps(meta, indent=2))

    n, k, length = len(out), newey_west_lag(len(out)), rule_block_length(len(out))
    print(f'Saved {path.relative_to(ROOT.parent)}: n = {n} evaluation months', flush=True)
    print(f'Mean net return: Q0 {out.q0.mean():.4f}, Q1 {out.q1.mean():.4f} per month')
    print(f'Mean utility difference Y = {out.y.mean():.5f}, sd {out.y.std(ddof=1):.5f}')
    intervals = [('naive (iid)', naive_ci(out.y)), (f'HAC, k = {k}', hac_ci(out.y, k)),
                 (f'HAC, k = {andrews_lag(out.y)} (Andrews)', hac_ci(out.y, 'andrews')),
                 (f'boot, L = {length}', bootstrap_ci(out.y, block_length=length, k=k)),
                 ('self-normalised', self_normalised_ci(out.y))]
    for name, ci in intervals:
        print(f'  95% CI {name:24s}: [{ci.low:.5f}, {ci.high:.5f}], width {ci.width:.5f}')


if __name__ == '__main__':
    main()
