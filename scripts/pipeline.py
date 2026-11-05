"""Rolling ridge pipeline: paired utility differences Y_t with and without the additional features.

Run: pixi run python scripts/pipeline.py              (real data, data/monthly)
     pixi run python scripts/pipeline.py --synthetic  (fake data in data/synthetic)
Choices (window, preview, portfolio, costs, utility) live in config.py.
Output: data/results/y_series_<source>.csv with one row per evaluation date.
"""
import argparse
import json
from pathlib import Path

import config as cfg
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'data'


def load_data(data_dir):
    "Read only the keys, outcome and selected features; return the panel and both feature lists."
    groups = json.loads((data_dir / 'feature_groups.json').read_text()) # read the json to know where is the separation between baseline and additional 
    baseline, additional = groups['baseline'], groups['additional']    # baseline = B_t, additional = Z_t
    columns = ['permno', 'yyyymm', 'target_date', 'target_ret_1m'] + baseline + additional  # useful columns
    panel = pd.read_parquet(data_dir / 'panel.parquet', columns=columns)
    panel[baseline + additional] = panel[baseline + additional].astype(float) # convert
    panel['target_ret_1m'] = panel.target_ret_1m.astype(float) #convert
    return panel, baseline, additional     # panel contains everyting columns next to the other

# baseline and additional contain two list with the names of the columns 


def rank_normalise(panel, features):
    "Cross-sectional ranks per month, scaled to mean 0 and variance about 1; missing -> 0."
    "Put all the features at the same scale, before giving it to ridge"
    ranks = panel.groupby('yyyymm')[features].rank(pct=True)   # month by month, rank the stock according to each features and exprime rank in %, 1/N for the smallest and 1 for the largest
    counts = panel.groupby('yyyymm')[features].transform('count') # count number of values not missing
    # Map ranks 1/N..1 onto a centred uniform, then scale by sqrt(12) for unit variance.
    centred = (ranks - 0.5 * (1 + 1 / counts)) * np.sqrt(12)  # we substract the mean of the rank 
    return centred.fillna(0.0)


def by_month(panel, baseline, additional):
    "Split the panel into per-month arrays: X^(0) = B_t and X^(1) = (B_t, Z_t)."
    x = rank_normalise(panel, baseline + additional)
    months = {}
    for month, rows in panel.groupby('yyyymm').groups.items():   # for each month we fill it with 6 elements
        ret = panel.loc[rows, 'target_ret_1m'].to_numpy()
        months[month] = {
            'permno': panel.loc[rows, 'permno'].to_numpy(),
            'target_date': panel.loc[rows[0], 'target_date'],
            'x0': x.loc[rows, baseline].to_numpy(),
            'x1': x.loc[rows, baseline + additional].to_numpy(),
            'ret': ret,
            # Training target: return in excess of the month's cross-sectional mean.
            'y': ret - np.nanmean(ret) if np.isfinite(ret).any() else ret, # excess of the monthly month
        }
    return months


def ridge_path(x, y, alphas):
    "Ridge coefficients for every alpha at once (closed form through one SVD)."

    """Minimises (1/N) ||y - c - X b||^2 + alpha ||b||^2 with an unpenalised intercept c.
    Returns the intercepts (A,) and coefficients (p, A) for the A values of alpha.
    """
    x_mean, y_mean = x.mean(axis=0), y.mean()
    u, s, vt = np.linalg.svd(x - x_mean, full_matrices=False)
    # b(alpha) = V diag(s / (s^2 + N alpha)) U' y
    shrink = s[:, None] / (s[:, None] ** 2 + len(y) * alphas[None, :])
    coef = vt.T @ (shrink * (u.T @ (y - y_mean))[:, None]) 
    return y_mean - x_mean @ coef, coef


def fit(train, key):
    "Tune alpha on the last VALIDATION_MONTHS of the window, then refit on the whole window."

    "`train` is the list of per-month dicts for t-l, ..., t-1 in chronological order."
    
    def stack(part):
        x = np.vstack([m[key] for m in part]) # select the x : x_1 or x_0 
        y = np.concatenate([m['y'] for m in part])
        keep = np.isfinite(y)  # stocks without an observed next-month return are not labels
        return x[keep], y[keep]

    x_fit, y_fit = stack(train[:-cfg.VALIDATION_MONTHS])
    x_val, y_val = stack(train[-cfg.VALIDATION_MONTHS:])
    intercept, coef = ridge_path(x_fit, y_fit, cfg.ALPHAS)
    mse = ((y_val[:, None] - intercept - x_val @ coef) ** 2).mean(axis=0)
    alpha = cfg.ALPHAS[np.argmin(mse)]

    x_all, y_all = stack(train)
    intercept, coef = ridge_path(x_all, y_all, np.array([alpha]))
    return intercept[0], coef[:, 0], alpha


def portfolio(prediction, permno):
    """Weights on every stock of the month, from the cross-sectional ranking of predictions."""
    " highest rank = positive weight, lowest rank = negative weight"
    order = np.argsort(prediction) # find the rank of each stock with position, from smalest to largest 
    weights = pd.Series(0.0, index=permno) 
    # Centred ranks, scaled so the long side sums to +1 and the short side to -1.
    centred = np.argsort(order) - (len(prediction) - 1) / 2
    weights[:] = 2 * centred / np.abs(centred).sum() # scale the weights to be in -1, 1
    return weights


def utility(q):
    """Log utility u(q) = log(1 + q), defined for net returns above -1."""
    if np.any(q <= -1):
        raise ValueError('log utility needs net returns above -1')
    return np.log1p(q)


def run(months):
    "For each month of the preview, train the model with Z and without Z build portfolios and compute returns and deduct Y_t"
    """Roll through the preview: train on t-l..t-1, trade at t, record Q_t^(0), Q_t^(1) and Y_t."""
    calendar = sorted(m for m in months if cfg.PREVIEW_START <= m <= cfg.PREVIEW_END) # prepare the calandar and check settings
    expected = pd.period_range(str(cfg.PREVIEW_START), str(cfg.PREVIEW_END), freq='M') # keep only preview months and sort them
    if len(calendar) != len(expected):
        raise ValueError('Missing months inside the preview window')
    if len(calendar) <= cfg.WINDOW:
        raise ValueError('The preview must contain more months than the training window')
    if cfg.WINDOW <= cfg.VALIDATION_MONTHS:
        raise ValueError('The training window must be longer than the validation block')

    previous = {'x0': pd.Series(dtype=float), 'x1': pd.Series(dtype=float)} # keep the weight from previous month for each model, useful for transaciton cost
    rows = []
    for i in range(cfg.WINDOW, len(calendar)): # n = 240 - 60 so 180 evaluations date
        train = [months[m] for m in calendar[i - cfg.WINDOW:i]] # train i = 60 so month 0 to 59 for the first itteration
        now = months[calendar[i]] # after eveerything slides of one month
        # A held stock without a next-month return (e.g. delisted) earns 0: we cannot drop it
        # in advance without using future information.
        realised = np.nan_to_num(now['ret'], nan=0.0)
        row = {'yyyymm': calendar[i], 'target_date': now['target_date'],
               'n_stocks': len(realised), 'n_missing_ret': int(np.isnan(now['ret']).sum())}
        for j, key in enumerate(['x0', 'x1']): # two models without Z and with Z
            intercept, coef, alpha = fit(train, key)
            w = portfolio(intercept + now[key] @ coef, now['permno'])
            # Trading cost on the change in holdings (previous weights, not drifted).
            turnover = w.sub(previous[key], fill_value=0.0).abs().sum()
            q = w.to_numpy() @ realised - cfg.COST_BPS / 1e4 * turnover
            row |= {f'q{j}': q, f'alpha{j}': alpha, f'turnover{j}': turnover}
            previous[key] = w
        rows.append(row)

    out = pd.DataFrame(rows)
    out['y'] = utility(out.q1.to_numpy()) - utility(out.q0.to_numpy())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--synthetic', action='store_true', help='use data/synthetic instead of data/monthly')
    source = 'synthetic' if parser.parse_args().synthetic else 'monthly'

    panel, baseline, additional = load_data(ROOT / source)
    print(f'{len(panel):,} stock-months; {len(baseline)} baseline and {len(additional)} additional features',
          flush=True)
    out = run(by_month(panel, baseline, additional))

    (ROOT / 'results').mkdir(exist_ok=True)
    path = ROOT / 'results' / f'y_series_{source}.csv'
    out.to_csv(path, index=False)

    n, mean, sd = len(out), out.y.mean(), out.y.std(ddof=1)
    print(f'Saved {path.relative_to(ROOT.parent)}: n = {n} evaluation months', flush=True)
    print(f'Mean net return: Q0 {out.q0.mean():.4f}, Q1 {out.q1.mean():.4f} per month')
    print(f'Mean utility difference Y = {mean:.5f}, sd {sd:.5f}, iid standard error {sd / np.sqrt(n):.5f} '
          '(ignores serial dependence: see Part 2 for HAC)')


if __name__ == '__main__':
    main()
