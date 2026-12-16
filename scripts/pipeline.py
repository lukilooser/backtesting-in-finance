"""The rolling ridge strategy, run with and without the additional features, and the monthly gain Y_t.

Each month t we train on the months t - window, ..., t - 1, build a long-short book from the predictions,
trade it at t and record the net returns Q_t^(0) (B only) and Q_t^(1) (B and Z). All choices come from
config.Settings. scripts/final_run.py runs the whole analysis on top of this module; running this file
alone gives Y_t and its intervals, which states.py and sensitivity.py can then read.

Run: pixi run python scripts/pipeline.py               (real data in data/monthly)
     pixi run python scripts/pipeline.py --synthetic   (the panel of synthetic.py in data/synthetic)
Output: data/results/y_series_<source>.csv and .json, and data/results/intervals_<source>.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from config import Settings
from decision import interval_report, read_grid

DATA = Path(__file__).resolve().parents[1] / 'data'


def load_data(data_dir):
    """The panel with only the keys, the outcome and the two feature groups listed in feature_groups.json."""
    groups = json.loads((data_dir / 'feature_groups.json').read_text())
    baseline, additional = groups['baseline'], groups['additional']
    columns = ['permno', 'yyyymm', 'target_date', 'target_ret_1m'] + baseline + additional
    panel = pd.read_parquet(data_dir / 'panel.parquet', columns=columns)
    panel[baseline + additional] = panel[baseline + additional].astype(float)
    panel['target_ret_1m'] = panel.target_ret_1m.astype(float)
    return panel, baseline, additional


def rank_normalise(panel, features, scale='unit_variance'):
    """Rank each feature across the stocks of the same month and centre the ranks; missing values get 0.

    'unit_variance' scales the centred ranks to variance about 1. 'half' maps them exactly onto
    [-0.5, 0.5]; for ridge this is the same as a penalty about 12 times larger. Only stocks of the same
    month are used, so there is nothing to fit and no look-ahead.
    """
    ranks = panel.groupby('yyyymm')[features].rank(pct=True)          # 1/N for the smallest, 1 for the largest
    counts = panel.groupby('yyyymm')[features].transform('count')
    centred = ranks - 0.5 * (1 + 1 / counts)
    if scale == 'unit_variance':
        centred = centred * np.sqrt(12)                                # a uniform on [-1/2, 1/2] has variance 1/12
    elif scale == 'half':
        centred = (centred * counts / (counts - 1)).where(counts > 1, 0.0)
    else:
        raise ValueError(f'Unknown feature scale {scale!r}')
    return centred.fillna(0.0)


def feature_coverage(panel, features, settings):
    """Share of present values of each feature over the preview. Only features are looked at, never returns."""
    preview = panel[(panel.yyyymm >= settings.preview_start) & (panel.yyyymm <= settings.preview_end)]
    if preview.empty:
        raise ValueError('the panel has no row inside the preview window')
    return preview[features].notna().mean()


def select_features(panel, baseline, additional, settings):
    """Drop the features present in less than settings.min_feature_coverage of the preview.

    Returns the kept baseline and additional features and {dropped feature: coverage}.
    """
    coverage = feature_coverage(panel, baseline + additional, settings)
    dropped = {f: float(c) for f, c in coverage.items() if c < settings.min_feature_coverage}
    kept_baseline = [f for f in baseline if f not in dropped]
    kept_additional = [f for f in additional if f not in dropped]
    if not kept_baseline or not kept_additional:
        raise ValueError('the coverage rule leaves a feature group empty')
    return kept_baseline, kept_additional, dropped


def by_month(panel, baseline, additional, settings=None):
    """Split the panel into one dict of arrays per month: x0 = B, x1 = (B, Z), the returns and the target."""
    settings = Settings() if settings is None else settings
    x = rank_normalise(panel, baseline + additional, settings.feature_scale)
    months = {}
    for month, rows in panel.groupby('yyyymm').groups.items():
        ret = panel.loc[rows, 'target_ret_1m'].to_numpy()
        months[month] = {
            'permno': panel.loc[rows, 'permno'].to_numpy(),
            'target_date': panel.loc[rows[0], 'target_date'],
            'x0': x.loc[rows, baseline].to_numpy(),
            'x1': x.loc[rows, baseline + additional].to_numpy(),
            'ret': ret,
            # The ridge learns the return minus the month's mean. Since the features are centred within
            # the month, this only changes the intercept.
            'y': ret - np.nanmean(ret) if settings.target == 'excess' and np.isfinite(ret).any() else ret,
        }
    return months


def ridge_path(x, y, alphas):
    """Ridge fits for every penalty at once, through one SVD.

    Minimises (1/N) ||y - c - X b||^2 + alpha ||b||^2 with an unpenalised intercept c. Returns the
    intercepts (A,) and the coefficients (p, A) for the A penalties.
    """
    x_mean, y_mean = x.mean(axis=0), y.mean()
    u, s, vt = np.linalg.svd(x - x_mean, full_matrices=False)
    shrink = s[:, None] / (s[:, None] ** 2 + len(y) * alphas[None, :])     # b = V diag(s / (s^2 + N alpha)) U'y
    coef = vt.T @ (shrink * (u.T @ (y - y_mean))[:, None])
    return y_mean - x_mean @ coef, coef


def fit(train, key, settings):
    """Choose the penalty on the last validation months of the window, then refit on the whole window.

    `train` lists the month dicts of the window in order; `key` is 'x0' (B) or 'x1' (B and Z).
    """
    def stack(part):
        x = np.vstack([m[key] for m in part])
        y = np.concatenate([m['y'] for m in part])
        keep = np.isfinite(y)          # a stock without next-month return is not a label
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


def portfolio(prediction, permno, settings=None):
    """Long-short weights for the month: the long side sums to +1 and the short side to -1.

    'rank': every stock gets a weight proportional to its centred rank. 'top_bottom': 1/k on the k highest
    predictions and -1/k on the k lowest, with k = floor(book_fraction N), and 0 elsewhere.
    """
    settings = Settings() if settings is None else settings
    order = np.argsort(prediction)
    weights = pd.Series(0.0, index=permno)
    if settings.book == 'rank':
        centred = np.argsort(order) - (len(prediction) - 1) / 2
        weights[:] = 2 * centred / np.abs(centred).sum()
    elif settings.book == 'top_bottom':
        if len(prediction) < 2:
            raise ValueError('a top-bottom book needs at least two stocks')
        k = max(1, int(np.floor(settings.book_fraction * len(prediction))))
        values = np.zeros(len(prediction))
        values[order[-k:]], values[order[:k]] = 1 / k, -1 / k
        weights[:] = values
    else:
        raise ValueError(f'Unknown book {settings.book!r}')
    return weights


def utility(q, settings):
    """log(1 + q) or -exp(-eta q), as chosen in the settings."""
    q = np.asarray(q, dtype=float)
    if settings.utility == 'log':
        if np.any(q <= -1):
            raise ValueError('log utility needs net returns above -1')
        return np.log1p(q)
    if settings.utility == 'exp':
        return -np.exp(-settings.eta * q)
    raise ValueError(f'Unknown utility {settings.utility!r}')


def run(months, settings):
    """Roll through the preview and return one row per evaluation month with Q_t^(0), Q_t^(1) and Y_t."""
    calendar = sorted(m for m in months if settings.preview_start <= m <= settings.preview_end)
    if len(calendar) != settings.preview_months:
        raise ValueError('Missing months inside the preview window')

    # Last month's weights, for the trading cost. This links neighbouring months, one more source of
    # dependence in Y_t.
    previous = {'x0': pd.Series(dtype=float), 'x1': pd.Series(dtype=float)}
    rows = []
    for i in range(settings.window, len(calendar)):
        train = [months[m] for m in calendar[i - settings.window:i]]
        now = months[calendar[i]]
        # A stock without next-month return (delisted, for example) earns 0: we could not have known in
        # advance that it would drop out.
        realised = np.nan_to_num(now['ret'], nan=0.0)
        row = {'yyyymm': calendar[i], 'target_date': now['target_date'],
               'n_stocks': len(realised), 'n_missing_ret': int(np.isnan(now['ret']).sum())}
        for j, key in enumerate(['x0', 'x1']):
            intercept, coef, alpha = fit(train, key, settings)
            w = portfolio(intercept + now[key] @ coef, now['permno'], settings)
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

    panel, baseline, additional = load_data(DATA / source)
    baseline, additional, dropped = select_features(panel, baseline, additional, settings)
    print(f'{len(panel):,} stock-months; {len(baseline)} baseline and {len(additional)} additional features',
          flush=True)
    if dropped:
        print(f'Dropped (coverage below {settings.min_feature_coverage:.0%} over the preview): '
              + ', '.join(f'{f} {c:.0%}' for f, c in dropped.items()))
    out = run(by_month(panel, baseline, additional, settings), settings)

    (DATA / 'results').mkdir(exist_ok=True)
    path = DATA / 'results' / f'y_series_{source}.csv'
    out.to_csv(path, index=False)
    meta = {'source': source, 'settings': settings.to_dict(), 'baseline': baseline, 'additional': additional,
            'dropped_features': dropped}
    path.with_suffix('.json').write_text(json.dumps(meta, indent=2))

    report = interval_report(out.y.to_numpy(), settings)
    report.to_csv(path.with_name(f'intervals_{source}.csv'), index=False)
    print(f'Saved {path.relative_to(DATA.parent)} and intervals_{source}.csv: n = {len(out)} evaluation months',
          flush=True)
    print(f'Mean net return: Q0 {out.q0.mean():.4f}, Q1 {out.q1.mean():.4f} per month')
    print(f'Mean utility difference Y = {out.y.mean():.5f}, sd {out.y.std(ddof=1):.5f}')
    kind = 'one-sided lower bound' if settings.sided == 'lower' else 'CI'
    for row in report.itertuples():
        print(f'  {settings.confidence:.1%} {kind} {row.method:16s} ({row.role:10s}): '
              f'[{row.low:.5f}, {row.high:.5f}], width {row.width:.5f}, {row.sign}')
    print(f'Conclusion: {read_grid(report)}')


if __name__ == '__main__':
    main()
